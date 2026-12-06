// Unit tests for GrammarLogitsProcessor over a 128-char ASCII vocab.

#include "rtp_llm/cpp/models/logits_processor/GrammarLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/config/ModelConfig.h"
#include "rtp_llm/cpp/engine_base/grammar/RtpGrammarMatcher.h"
#include "rtp_llm/cpp/engine_base/grammar/XGrammarBackend.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/models/logits_processor/BitmaskUtils.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/utils/ErrorCode.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "kmonitor/client/metric/GaugeMetric.h"
#include "kmonitor/client/metric/QpsMetric.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <cstdlib>
#include <optional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <xgrammar/tokenizer_info.h>
#if USING_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <chrono>
#include <future>
#include <thread>
#endif

namespace rtp_llm {

static_assert(std::is_base_of_v<BaseLogitsProcessor, GrammarLogitsProcessor>);
namespace {

class ScopedServingMetrics {
public:
    ScopedServingMetrics() {
        const char* value = std::getenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE");
        if (value) {
            old_gate_ = value;
        }
        ::unsetenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE");
        startKmonServiceStatus(nullptr);
        setKmonServiceServing(true);
    }
    ~ScopedServingMetrics() {
        stopKmonServiceStatus();
        if (old_gate_) {
            ::setenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE", old_gate_->c_str(), 1);
        }
    }

private:
    std::optional<std::string> old_gate_;
};

xgrammar::TokenizerInfo makeAsciiTokenizerInfo(int vocab_size = 128) {
    std::vector<std::string> vocab;
    vocab.reserve(vocab_size);
    for (int i = 0; i < vocab_size; ++i) {
        vocab.emplace_back(1, static_cast<char>(i));
    }
    return xgrammar::TokenizerInfo(vocab,
                                   xgrammar::VocabType::RAW,
                                   vocab_size,
                                   /*stop_token_ids=*/std::vector<int32_t>{0});
}

GrammarConfig grammarConfig(bool terminate_without_stop_token = true) {
    GrammarConfig cfg;
    cfg.num_workers                  = 2;
    cfg.compiler_cache_bytes         = -1;
    cfg.terminate_without_stop_token = terminate_without_stop_token;
    return cfg;
}

std::shared_ptr<XGrammarBackend> makeBackend(bool terminate_without_stop_token = true, int vocab_size = 128) {
    return XGrammarBackend::create(makeAsciiTokenizerInfo(vocab_size).SerializeJSON(),
                                   grammarConfig(terminate_without_stop_token));
}

struct ProcessorBundle {
    std::shared_ptr<GrammarLogitsProcessor> proc;
    std::shared_ptr<RtpGrammarMatcher>      matcher;

    GrammarLogitsProcessor* operator->() const noexcept {
        return proc.get();
    }
};

ProcessorBundle makeProcessorFromKey(const std::shared_ptr<XGrammarBackend>& backend,
                                     const GrammarKeyCpp&                    key,
                                     int64_t                                 eos_token_id = 0) {
    EXPECT_TRUE(backend);
    if (!backend) {
        return {};
    }
    auto matcher_or = backend->createMatcherFromKey(key);
    EXPECT_TRUE(matcher_or.ok()) << matcher_or.status().ToString();
    if (!matcher_or.ok()) {
        return {};
    }
    auto matcher = matcher_or.value();
    auto proc    = std::make_shared<GrammarLogitsProcessor>(matcher, eos_token_id);
    return {std::move(proc), std::move(matcher)};
}

// The test backend enables terminate_without_stop_token, so the matcher flips IsTerminated()
// the moment the regex completes.
ProcessorBundle makeProcessor(const std::shared_ptr<XGrammarBackend>& backend, const std::string& regex) {
    return makeProcessorFromKey(backend, {"regex", regex});
}

bool rowAllows(const std::vector<int32_t>& bm, size_t words, int row, int token) {
    const int32_t word = bm[static_cast<size_t>(row) * words + token / 32];
    return (static_cast<uint32_t>(word) & (1u << (token % 32))) != 0u;
}

TEST(GrammarFactoryLifecycleTest, ShutdownReleasesMetricsReporterAndAllowsReinitialization) {
    ModelConfig model_config;
    auto config = grammarConfig();
    config.tokenizer_info_json = makeAsciiTokenizerInfo().SerializeJSON();
    for (int attempt = 0; attempt < 2; ++attempt) {
        kmonitor::MetricsTags tags;
        auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "grammar_shutdown_test", tags);
        std::weak_ptr<kmonitor::MetricsReporter> lifetime = reporter;
        LogitsProcessorFactory::init(model_config, config, "", std::move(reporter));
        ASSERT_FALSE(lifetime.expired());
        LogitsProcessorFactory::shutdown();
        EXPECT_TRUE(lifetime.expired());
        LogitsProcessorFactory::shutdown();
    }
}

SamplerInputs makeSamplerInputs(torch::Tensor logits) {
    SamplerInputs inputs;
    inputs.logits = std::move(logits);
    return inputs;
}

std::vector<float> logitsVec(const torch::Tensor& logits) {
    auto cpu = logits.to(torch::kFloat32).cpu().contiguous();
    return std::vector<float>(cpu.data_ptr<float>(), cpu.data_ptr<float>() + cpu.numel());
}

void expectTokenAllowed(const std::vector<float>& logits, int token) {
    ASSERT_LT(token, static_cast<int>(logits.size()));
    EXPECT_FLOAT_EQ(logits[token], 0.0f);
}

void expectTokenMasked(const std::vector<float>& logits, int token) {
    ASSERT_LT(token, static_cast<int>(logits.size()));
    EXPECT_LT(logits[token], -1e20f);
}

bool matcherTerminated(const RtpGrammarMatcher& matcher) {
    auto terminated = matcher.isTerminated();
    EXPECT_TRUE(terminated.ok());
    return terminated.ok() && terminated.value();
}

bool acceptMatcherToken(RtpGrammarMatcher& matcher, int32_t token) {
    auto accepted = matcher.acceptToken(token);
    EXPECT_TRUE(accepted.ok());
    return accepted.ok() && accepted.value();
}

std::string makeReasoningStructuralTag(int budget) {
    return R"({"type":"structural_tag","format":{"type":"sequence","elements":[)"
           R"({"type":"tag","begin":"","content":{"type":"any_text","max_tokens":)"
           + std::to_string(budget) + R"(},"end":"z"},{"type":"regex","pattern":"a"}]}})";
}

std::string makeReasoningStructuralTagWithTokenEnd(int budget, int end_token_id) {
    return R"({"type":"structural_tag","format":{"type":"sequence","elements":[)"
           R"({"type":"tag","begin":"","content":{"type":"any_text","max_tokens":)"
           + std::to_string(budget) + R"(},"end":{"type":"token","token":)" + std::to_string(end_token_id)
           + R"(}},{"type":"regex","pattern":"a"}]}})";
}

constexpr char kK3ThinkToResponse[] = "<|close|>think<|sep|><|open|>response<|sep|>";

std::string makeK3ReasoningStructuralTag(int budget) {
    return R"({"type":"structural_tag","format":{"type":"sequence","elements":[)"
           R"({"type":"tag","begin":"","content":{"type":"any_text","max_tokens":)"
           + std::to_string(budget) + R"(},"end":")" + kK3ThinkToResponse
           + R"("},{"type":"regex","pattern":"a"}]}})";
}

std::string makeUnboundedAnyTextStructuralTag() {
    return R"({"type":"structural_tag","format":{"type":"any_text"}})";
}

constexpr int kA   = 'a';  // token id 97
constexpr int kB   = 'b';  // token id 98
constexpr int kC   = 'c';  // token id 99
constexpr int kD   = 'd';  // token id 100
constexpr int kX   = 'x';  // token id 120
constexpr int kEos = 0;    // stop token in makeAsciiTokenizerInfo
constexpr int kZ   = 'z';  // structural-tag think end in makeReasoningStructuralTag

int expectCapOk(ErrorResult<int>&& result) {
    EXPECT_TRUE(result.ok()) << result.status().ToString();
    return result.ok() ? result.value() : -1;
}

}  // namespace

TEST(GrammarLogitsProcessorTest, FactoryShutdownReleasesReporterAfterProcessorsDrainAndAllowsReinitialization) {
    auto grammar_config                = grammarConfig();
    grammar_config.tokenizer_info_json = makeAsciiTokenizerInfo().SerializeJSON();

    for (int generation = 0; generation < 2; ++generation) {
        SCOPED_TRACE(generation);
        auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
        std::weak_ptr<kmonitor::MetricsReporter> reporter_lifetime = reporter;
        LogitsProcessorFactory::init(ModelConfig{}, grammar_config, "", std::move(reporter));

        auto input                    = std::make_shared<GenerateInput>();
        input->input_ids              = torch::tensor({0}, torch::kInt32);
        input->generate_config        = std::make_shared<GenerateConfig>();
        input->generate_config->regex = "ab";
        auto processors               = LogitsProcessorFactory::createLogitsProcessors(input, 1, 1, 0);
        EXPECT_TRUE(processors.ok());
        EXPECT_FALSE(reporter_lifetime.expired());

        LogitsProcessorFactory::shutdown();
        EXPECT_FALSE(reporter_lifetime.expired());
        LogitsProcessorFactory::shutdown();

        // Live processors retain the reporter for timeout metrics after backend shutdown.
        ASSERT_TRUE(processors.ok());
        ASSERT_EQ(processors.value().size(), 1);
        EXPECT_FALSE(processors.value().front()->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
        processors.value().clear();
        EXPECT_TRUE(reporter_lifetime.expired());
    }
}

TEST(GrammarLogitsProcessorTest, ProcessMasksInitialDecodeState) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    auto logits = torch::zeros({1, 128}, torch::kFloat32);
    auto inputs = makeSamplerInputs(logits);
    auto error  = proc->process(inputs, 0, 1);

    auto values = logitsVec(logits);
    expectTokenAllowed(values, kA);
    expectTokenMasked(values, kB);
    expectTokenMasked(values, kX);
    EXPECT_FALSE(error.has_value());
}

TEST(GrammarLogitsProcessorTest, ThreeConsecutiveTimeoutsDisableDecodeAndSpeculativeConstraints) {
    auto proc           = makeProcessor(makeBackend(false), "a*");
    auto initial_logits = torch::zeros({1, 128}, torch::kFloat32);
    ASSERT_FALSE(proc->process(makeSamplerInputs(initial_logits), 0, 1).has_value());
    expectTokenMasked(logitsVec(initial_logits), kX);
    // Force slow updates without sleeping; only production configuration requires a positive budget.
    proc->update_timeout_ms_            = 0;
    const size_t               words    = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    const int32_t              drafts[] = {kA, kX};
    std::vector<int32_t>       masks(3 * words);
    SpecLogitsProcessorRequest request{drafts, 2, masks.data(), words, 128};
    for (int round = 1; round <= 3; ++round) {
        SCOPED_TRACE(round);
        proc->update_timeout_ms_ = 0;
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
        EXPECT_EQ(proc->updateTimedOut(), round == 3);
        EXPECT_TRUE(proc->isStateful());
        EXPECT_EQ(proc->committedOutputLen(), round);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), round);
        proc->update_timeout_ms_ = std::numeric_limits<int>::max();
        auto logits              = torch::zeros({1, 128}, torch::kFloat32);
        ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
        if (round < 3) {
            expectTokenAllowed(logitsVec(logits), kA);
            expectTokenMasked(logitsVec(logits), kX);
            EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
            EXPECT_FALSE(rowAllows(masks, words, 0, kX));
        } else {
            EXPECT_TRUE(torch::equal(logits, torch::zeros_like(logits)));
            std::fill(masks.begin(), masks.end(), 0);
            EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 2);
            for (auto word : masks) {
                EXPECT_EQ(word, SpecLogitsProcessorRequest::kBitmaskAllowAll);
            }
        }
        // Fast verification must not reset the independent update streak.
        EXPECT_EQ(proc->consecutive_update_timeouts_, round);
        EXPECT_EQ(proc->consecutive_verify_timeouts_, 0);
        // Draft accepts and rollbacks must not count as committed updates.
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), round);
        EXPECT_EQ(proc->committedOutputLen(), round);
    }
    // A larger budget cannot revive the grammar. Even illegal grammar tokens
    // advance stream parity after degradation without touching the matcher.
    proc->update_timeout_ms_ = std::numeric_limits<int>::max();
    ASSERT_FALSE(proc->updateStatus(torch::tensor({{kX, kB}}, torch::kInt32), 2).has_value());
    EXPECT_TRUE(proc->updateTimedOut());
    EXPECT_TRUE(proc->isStateful());
    EXPECT_EQ(proc->committedOutputLen(), 5);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 3);
    auto logits   = torch::arange(128, torch::kFloat32).reshape({1, 128});
    auto original = logits.clone();
    ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
    EXPECT_TRUE(torch::equal(logits, original));
}

TEST(GrammarLogitsProcessorTest, SlowSpeculativeVerificationSurvivesFastCommitsAndRestoresState) {
    auto                             proc     = makeProcessor(makeBackend(false), "a*");
    const size_t                     words    = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    const int32_t                    drafts[] = {kA, kX};
    std::vector<int32_t>             masks(3 * words, 0);
    const SpecLogitsProcessorRequest request{drafts, 2, masks.data(), words, 128};
    proc->update_timeout_ms_ = std::numeric_limits<int>::max();
    ASSERT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
    const auto expected_masks = masks;
    for (int round = 1; round <= 3; ++round) {
        SCOPED_TRACE(round);
        std::fill(masks.begin(), masks.end(), 0);
        proc->update_timeout_ms_ = 0;
        const int cap            = expectCapOk(proc->prepareSpeculative(request));
        EXPECT_EQ(proc->updateTimedOut(), round == 3);
        EXPECT_TRUE(proc->isStateful());
        EXPECT_EQ(proc->consecutive_verify_timeouts_, round);
        EXPECT_EQ(proc->consecutive_update_timeouts_, 0);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), round - 1);
        EXPECT_EQ(proc->committedOutputLen(), round - 1);
        // Even the third slow verification returns the result it computed.
        EXPECT_EQ(cap, 1);
        EXPECT_EQ(masks, expected_masks);
        proc->update_timeout_ms_ = std::numeric_limits<int>::max();
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
        EXPECT_TRUE(proc->isStateful());
        EXPECT_EQ(proc->committedOutputLen(), round);
        EXPECT_EQ(proc->consecutive_verify_timeouts_, round);
        EXPECT_EQ(proc->consecutive_update_timeouts_, 0);
    }
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 2);
    EXPECT_EQ(proc->committedOutputLen(), 3);
    auto       logits   = torch::arange(128, torch::kFloat32).reshape({1, 128});
    const auto original = logits.clone();
    ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
    EXPECT_TRUE(torch::equal(logits, original));
    std::fill(masks.begin(), masks.end(), 0);
    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 2);
    for (const auto word : masks) {
        EXPECT_EQ(word, SpecLogitsProcessorRequest::kBitmaskAllowAll);
    }
    ASSERT_FALSE(proc->updateStatus(torch::tensor({{kX, kB}}, torch::kInt32), 2).has_value());
    EXPECT_TRUE(proc->updateTimedOut());
    EXPECT_TRUE(proc->isStateful());
    EXPECT_EQ(proc->committedOutputLen(), 5);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 2);
}

TEST(GrammarLogitsProcessorTest, ZeroDraftVerificationTimeoutPreservesCurrentBonusRow) {
    auto                             proc  = makeProcessor(makeBackend(false), "a*");
    const size_t                     words = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t>             masks(words, 0);
    const SpecLogitsProcessorRequest request{nullptr, 0, masks.data(), words, 128};
    proc->update_timeout_ms_ = 0;
    for (int round = 1; round <= 3; ++round) {
        SCOPED_TRACE(round);
        std::fill(masks.begin(), masks.end(), 0);
        EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 0);
        EXPECT_EQ(proc->updateTimedOut(), round == 3);
        EXPECT_EQ(proc->consecutive_verify_timeouts_, round);
        EXPECT_EQ(proc->consecutive_update_timeouts_, 0);
        EXPECT_TRUE(rowAllows(masks, words, 0, kA));
        EXPECT_FALSE(rowAllows(masks, words, 0, kX));
        EXPECT_TRUE(proc->isStateful());
        EXPECT_EQ(proc->committedOutputLen(), 0);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), 0);
    }
    std::fill(masks.begin(), masks.end(), 0);
    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 0);
    for (const auto word : masks) {
        EXPECT_EQ(word, SpecLogitsProcessorRequest::kBitmaskAllowAll);
    }
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 3);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 0);
}

TEST(GrammarLogitsProcessorTest, DisabledGrammarIgnoresCachedTerminalMask) {
    for (const bool verify_timeout : {false, true}) {
        SCOPED_TRACE(verify_timeout);
        auto proc                = makeProcessor(makeBackend(), "ab");
        proc->update_timeout_ms_ = 0;
        for (const int token : {kA, kB}) {
            ASSERT_FALSE(proc->updateStatus(torch::tensor({{token}}, torch::kInt32), 1).has_value());
        }
        ASSERT_TRUE(matcherTerminated(*proc.matcher));
        auto logits = torch::zeros({1, 128}, torch::kFloat32);
        ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
        expectTokenAllowed(logitsVec(logits), kEos);
        expectTokenMasked(logitsVec(logits), kX);

        const size_t                     words    = SpecLogitsProcessorRequest::bitmaskWordCount(128);
        const int32_t                    drafts[] = {kX, kX};
        std::vector<int32_t>             masks(3 * words, 0);
        const SpecLogitsProcessorRequest request{drafts, 2, masks.data(), words, 128};
        if (verify_timeout) {
            for (int round = 1; round <= 3; ++round) {
                EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 0);
                EXPECT_TRUE(rowAllows(masks, words, 0, kEos));
                EXPECT_FALSE(rowAllows(masks, words, 0, kA));
                EXPECT_EQ(proc->updateTimedOut(), round == 3);
            }
        } else {
            ASSERT_FALSE(proc->updateStatus(torch::tensor({{kEos}}, torch::kInt32), 1).has_value());
        }
        ASSERT_TRUE(proc->updateTimedOut());
        EXPECT_EQ(proc->committedOutputLen(), verify_timeout ? 2 : 3);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), 2);
        proc->update_timeout_ms_ = std::numeric_limits<int>::max();
        logits.fill_(1.0f);
        ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
        EXPECT_TRUE(torch::equal(logits, torch::ones_like(logits)));
        std::fill(masks.begin(), masks.end(), 0);
        EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 2);
        for (const auto word : masks) {
            EXPECT_EQ(word, SpecLogitsProcessorRequest::kBitmaskAllowAll);
        }
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kX, kB}}, torch::kInt32), 2).has_value());
        EXPECT_TRUE(proc->updateTimedOut());
        EXPECT_TRUE(proc->isStateful());
        EXPECT_EQ(proc->committedOutputLen(), verify_timeout ? 4 : 5);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), 2);
    }
}

TEST(GrammarLogitsProcessorTest, TimelyVerificationResetsOnlyVerificationStreak) {
    auto                             proc     = makeProcessor(makeBackend(false), "a*");
    const size_t                     words    = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    const int32_t                    drafts[] = {kA};
    std::vector<int32_t>             masks(2 * words);
    const SpecLogitsProcessorRequest request{drafts, 1, masks.data(), words, 128};
    proc->update_timeout_ms_ = 0;
    for (int round = 0; round < 2; ++round) {
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
        EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
    }
    EXPECT_FALSE(proc->updateTimedOut());
    EXPECT_EQ(proc->consecutive_update_timeouts_, 2);
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 2);
    proc->update_timeout_ms_ = std::numeric_limits<int>::max();
    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 0);
    EXPECT_EQ(proc->consecutive_update_timeouts_, 2);
    proc->update_timeout_ms_ = 0;
    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 1);
    // A timely update resets only its own counter, leaving this verification sample.
    proc->update_timeout_ms_ = std::numeric_limits<int>::max();
    ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
    EXPECT_EQ(proc->consecutive_update_timeouts_, 0);
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 1);
    proc->update_timeout_ms_ = 0;
    for (int round = 2; round <= 3; ++round) {
        EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
        EXPECT_EQ(proc->updateTimedOut(), round == 3);
    }
}

TEST(GrammarLogitsProcessorTest, VerificationErrorWinsOverThirdTimeout) {
    auto                       proc     = makeProcessor(makeBackend(false), "a*");
    const size_t               words    = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    const int32_t              drafts[] = {kA};
    std::vector<int32_t>       masks(2 * words);
    SpecLogitsProcessorRequest request{drafts, 1, masks.data(), words, 128};
    proc->update_timeout_ms_ = 0;
    for (int round = 0; round < 2; ++round) {
        EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
    }
    request.vocab_size = 127;
    for (const int budget_ms : {0, std::numeric_limits<int>::max()}) {
        SCOPED_TRACE(budget_ms);
        proc->update_timeout_ms_ = budget_ms;
        auto cap                 = proc->prepareSpeculative(request);
        ASSERT_FALSE(cap.ok());
        EXPECT_EQ(cap.status().code(), ErrorCode::GRAMMAR_VOCAB_EXCEEDS_MODEL_VOCAB);
        EXPECT_FALSE(proc->updateTimedOut());
        EXPECT_EQ(proc->consecutive_verify_timeouts_, 2);
        EXPECT_EQ(proc->consecutive_update_timeouts_, 0);
        EXPECT_EQ(proc->committedOutputLen(), 0);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), 0);
        EXPECT_TRUE(proc.matcher->finished());
        EXPECT_TRUE(rowAllows(masks, words, 0, kEos));
        EXPECT_FALSE(rowAllows(masks, words, 0, kA));
    }
}

TEST(GrammarLogitsProcessorTest, TimelyUpdateResetsConsecutiveTimeouts) {
    for (int slow_before_reset : {1, 2}) {
        SCOPED_TRACE(slow_before_reset);
        auto proc                = makeProcessor(makeBackend(false), "a*");
        proc->update_timeout_ms_ = 0;
        for (int i = 0; i < slow_before_reset; ++i) {
            ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
            EXPECT_EQ(proc->consecutive_update_timeouts_, i + 1);
            EXPECT_FALSE(proc->updateTimedOut());
        }
        proc->update_timeout_ms_ = std::numeric_limits<int>::max();
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
        EXPECT_FALSE(proc->updateTimedOut());
        EXPECT_EQ(proc->consecutive_update_timeouts_, 0);
        proc->update_timeout_ms_ = 0;
        for (int i = 1; i <= 3; ++i) {
            ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
            EXPECT_EQ(proc->updateTimedOut(), i == 3);
            EXPECT_EQ(proc->consecutive_update_timeouts_, i);
        }
    }
}

TEST(GrammarLogitsProcessorTest, EmptyUpdatesDoNotCountOrResetTimeouts) {
    auto proc                = makeProcessor(makeBackend(false), "a*");
    proc->update_timeout_ms_ = 0;
    const auto empty         = torch::empty({1, 0}, torch::kInt32);
    for (int i = 0; i < 3; ++i) {
        ASSERT_FALSE(proc->updateStatus(empty, 0).has_value());
    }
    EXPECT_FALSE(proc->updateTimedOut());
    EXPECT_EQ(proc->consecutive_update_timeouts_, 0);
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 0);
    EXPECT_EQ(proc->committedOutputLen(), 0);
    for (int i = 0; i < 2; ++i) {
        // An MTP batch with several tokens is one timed update.
        ASSERT_FALSE(proc->updateStatus(torch::full({1, 4}, kA, torch::kInt32), 4).has_value());
        EXPECT_FALSE(proc->updateTimedOut());
        EXPECT_EQ(proc->consecutive_update_timeouts_, i + 1);
    }
    const size_t                     words    = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    const int32_t                    drafts[] = {kA};
    std::vector<int32_t>             masks(2 * words);
    const SpecLogitsProcessorRequest request{drafts, 1, masks.data(), words, 128};
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
    }
    proc->update_timeout_ms_ = std::numeric_limits<int>::max();
    ASSERT_FALSE(proc->updateStatus(empty, 0).has_value());
    EXPECT_FALSE(proc->updateTimedOut());
    EXPECT_EQ(proc->consecutive_update_timeouts_, 2);
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 2);
    proc->update_timeout_ms_ = 0;
    ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
    EXPECT_TRUE(proc->updateTimedOut());
    ASSERT_FALSE(proc->updateStatus(empty, 0).has_value());
    EXPECT_TRUE(proc->updateTimedOut());
    EXPECT_EQ(proc->consecutive_update_timeouts_, 3);
    EXPECT_EQ(proc->consecutive_verify_timeouts_, 2);
    EXPECT_EQ(proc->committedOutputLen(), 9);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 9);
}

TEST(GrammarLogitsProcessorTest, RejectedTokenIsNotHiddenByTimeout) {
    auto proc                = makeProcessor(makeBackend(false), "a*");
    proc->update_timeout_ms_ = 0;
    for (int i = 0; i < 2; ++i) {
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
    }
    for (const int budget_ms : {0, std::numeric_limits<int>::max()}) {
        SCOPED_TRACE(budget_ms);
        proc->update_timeout_ms_ = budget_ms;
        auto error               = proc->updateStatus(torch::tensor({{kA, kX}}, torch::kInt32), 2);
        ASSERT_TRUE(error.has_value());
        EXPECT_EQ(error->code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), 2);
        EXPECT_EQ(proc->committedOutputLen(), 2);
        EXPECT_FALSE(proc->updateTimedOut());
        EXPECT_EQ(proc->consecutive_update_timeouts_, 2);
        EXPECT_EQ(proc->consecutive_verify_timeouts_, 0);
    }
    proc->update_timeout_ms_ = 0;
    ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
    EXPECT_TRUE(proc->updateTimedOut());
    EXPECT_EQ(proc->committedOutputLen(), 3);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 3);
}

TEST(GrammarLogitsProcessorTest, TimeoutReportsOnlyTheTransitionToDisabled) {
    ScopedServingMetrics serving_metrics;
    for (const bool verify_timeout : {false, true}) {
        SCOPED_TRACE(verify_timeout);
        auto monitor = std::make_shared<kmonitor::KMonitor>("grammar_update_test");
        monitor->SetServiceName("");
        auto  reporter        = std::make_shared<kmonitor::MetricsReporter>(monitor, "", kmonitor::MetricsTags());
        auto* metrics         = reporter->getMetricsGroup<RtpLLMGrammarMetrics>();
        auto  service_tags    = kmonTagsWithServiceStatus(&reporter->getTags());
        auto* compile_latency =
            dynamic_cast<kmonitor::GaugeMetric*>(metrics->compile_latency_us_metric->DeclareMetric(&service_tags));
        auto* timeout =
            dynamic_cast<kmonitor::QpsMetric*>(metrics->update_timeout_qps_metric->DeclareMetric(&service_tags));
        ASSERT_NE(compile_latency, nullptr);
        ASSERT_NE(timeout, nullptr);

        auto                             proc     = makeProcessor(makeBackend(false), "a*");
        const size_t                     words    = SpecLogitsProcessorRequest::bitmaskWordCount(128);
        const int32_t                    drafts[] = {kA};
        std::vector<int32_t>             masks(2 * words);
        const SpecLogitsProcessorRequest request{drafts, 1, masks.data(), words, 128};
        proc->metrics_reporter_  = reporter;
        proc->update_timeout_ms_ = std::numeric_limits<int>::max();
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA, kA}}, torch::kInt32), 2).has_value());
        EXPECT_FALSE(proc->updateTimedOut());
        EXPECT_EQ(proc->committedOutputLen(), 2);
        EXPECT_EQ(compile_latency->calculator_.Count(), 0);
        EXPECT_EQ(timeout->value_, 0);

        // A rejection without a timeout retains the existing error and emits no metric.
        auto error = proc->updateStatus(torch::tensor({{kX}}, torch::kInt32), 1);
        ASSERT_TRUE(error.has_value());
        EXPECT_EQ(error->code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
        EXPECT_EQ(compile_latency->calculator_.Count(), 0);
        EXPECT_EQ(timeout->value_, 0);

        proc->update_timeout_ms_ = 0;
        for (int round = 1; round <= 3; ++round) {
            if (verify_timeout) {
                EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
            } else {
                ASSERT_FALSE(proc->updateStatus(torch::tensor({{kA}}, torch::kInt32), 1).has_value());
            }
            EXPECT_EQ(proc->updateTimedOut(), round == 3);
            EXPECT_EQ(timeout->value_, round == 3 ? 1 : 0);
        }
        ASSERT_TRUE(proc->updateTimedOut());
        EXPECT_EQ(compile_latency->calculator_.Count(), 0);
        EXPECT_EQ(timeout->value_, 1);
        ASSERT_FALSE(proc->updateStatus(torch::tensor({{kX}}, torch::kInt32), 1).has_value());
        EXPECT_EQ(proc->committedOutputLen(), verify_timeout ? 3 : 6);
        EXPECT_EQ(proc.matcher->numAcceptedTokens(), verify_timeout ? 2 : 5);
        EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), 1);
        EXPECT_EQ(compile_latency->calculator_.Count(), 0);
        EXPECT_EQ(timeout->value_, 1);
        metrics->compile_latency_us_metric->UndeclareMetric(compile_latency);
        metrics->update_timeout_qps_metric->UndeclareMetric(timeout);
    }
}

TEST(GrammarLogitsProcessorTest, ProcessRejectsGrammarVocabExceedingModelVocab) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    auto logits = torch::zeros({1, 127}, torch::kFloat32);
    auto error  = proc->process(makeSamplerInputs(logits), 0, 1);

    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(error->code(), ErrorCode::GRAMMAR_VOCAB_EXCEEDS_MODEL_VOCAB);
}

#if USING_CUDA
TEST(GrammarLogitsProcessorTest, PendingMaskUploadSurvivesGrammarAdvance) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc    = makeProcessor(backend, "ab");
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto first   = torch::zeros({1, 128}, options);
    auto second  = torch::zeros({1, 128}, options);
    // CUDA lazy-loads packed_mask_logits on its first launch. Load it before
    // blocking the stream, otherwise module initialization waits for the host
    // callback and measures cold-start setup instead of async mask lifetime.
    ASSERT_FALSE(proc->process(makeSamplerInputs(first), 0, 1).has_value());
    first.zero_();
    ASSERT_EQ(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream().stream()), cudaSuccess);
    std::promise<void> release;
    auto               ready = release.get_future().share();
    ASSERT_EQ(cudaLaunchHostFunc(
                  at::cuda::getCurrentCUDAStream().stream(),
                  [](void* data) { static_cast<std::shared_future<void>*>(data)->wait(); },
                  &ready),
              cudaSuccess);
    std::thread releaser([&release] {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        release.set_value();
    });
    const auto  start        = std::chrono::steady_clock::now();
    const auto  first_error  = proc->process(makeSamplerInputs(first), 0, 1);
    const auto  update_error = proc->updateStatus(torch::tensor({kA}, torch::kInt32).reshape({1, 1}), 1);
    const auto  second_error = proc->process(makeSamplerInputs(second), 0, 1);
    const auto  elapsed =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    releaser.join();
    EXPECT_LT(elapsed, 250) << "grammar mask upload must not wait for preceding GPU work";
    EXPECT_FALSE(first_error.has_value());
    EXPECT_FALSE(update_error.has_value());
    EXPECT_FALSE(second_error.has_value());
    auto first_values  = logitsVec(first);
    auto second_values = logitsVec(second);
    expectTokenAllowed(first_values, kA);
    expectTokenMasked(first_values, kB);
    expectTokenMasked(second_values, kA);
    expectTokenAllowed(second_values, kB);
}
#endif

TEST(GrammarLogitsProcessorTest, ProcessAppliesPackedMaskOnGpuAcrossLogitDtypes) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);

    for (const auto dtype : {torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
        auto proc   = makeProcessor(backend, "ab");
        auto logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
        auto inputs = makeSamplerInputs(logits);

        ASSERT_FALSE(proc->process(inputs, 0, 1).has_value());
        auto values = logitsVec(logits);
        expectTokenAllowed(values, kA);
        expectTokenMasked(values, kB);
        expectTokenMasked(values, kX);
    }
}

TEST(GrammarLogitsProcessorTest, ProcessKeepsReasoningFreeUntilBudgetThenAppliesFinalGrammarOnGpu) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(backend, {"structural_tag", makeReasoningStructuralTag(/*budget=*/1)});

    auto reasoning_logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    ASSERT_FALSE(proc->process(makeSamplerInputs(reasoning_logits), 0, 1).has_value());
    expectTokenAllowed(logitsVec(reasoning_logits), kX);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kX}, torch::kInt32).reshape({1, 1}), 1).has_value());
    auto end_logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    ASSERT_FALSE(proc->process(makeSamplerInputs(end_logits), 0, 1).has_value());
    auto end_values = logitsVec(end_logits);
    expectTokenAllowed(end_values, kZ);
    expectTokenMasked(end_values, kX);
    expectTokenMasked(end_values, kA);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kZ}, torch::kInt32).reshape({1, 1}), 1).has_value());
    auto final_logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    ASSERT_FALSE(proc->process(makeSamplerInputs(final_logits), 0, 1).has_value());
    auto final_values = logitsVec(final_logits);
    expectTokenAllowed(final_values, kA);
    expectTokenMasked(final_values, kB);
}

TEST(GrammarLogitsProcessorTest, AllTrueXGrammarMaskIsANoopRatherThanFailure) {
    auto backend = makeBackend(/*terminate_without_stop_token=*/false);
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(backend, {"structural_tag", makeUnboundedAnyTextStructuralTag()});

    const size_t         words = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bitmask(words, SpecLogitsProcessorRequest::kBitmaskAllowAll);
    int64_t              dl_shape[2];
    DLTensor             dl     = makeSingleRowBitmaskView(bitmask.data(), static_cast<int32_t>(words), dl_shape);
    auto                 filled = proc.matcher->fillBitmask(&dl, 0);
    ASSERT_TRUE(filled.ok()) << filled.status().ToString();
    ASSERT_FALSE(filled.value()) << "unbounded any_text should produce an all-true mask";

    auto logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
    auto values = logitsVec(logits);
    expectTokenAllowed(values, kA);
    expectTokenAllowed(values, kX);
    expectTokenAllowed(values, kEos);
}

TEST(GrammarLogitsProcessorTest, InstanceDeclaresMtpAndCommittedStateContract) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto incremental = makeProcessor(backend, "ab");

    EXPECT_EQ(incremental->mtpCapability().mode, MtpProcessorMode::SPEC_VERIFY);
    ASSERT_TRUE(incremental->committedOutputLen().has_value());
    EXPECT_EQ(incremental->committedOutputLen().value(), 0);
}

TEST(GrammarLogitsProcessorTest, UpdateStatusAdvancesDecodeMaskState) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    auto token_a      = torch::tensor({kA}, torch::kInt32).reshape({1, 1});
    auto update_error = proc->updateStatus(token_a, 1);
    EXPECT_EQ(proc->committedOutputLen().value(), 1);
    ASSERT_FALSE(update_error.has_value());

    auto logits        = torch::zeros({1, 128}, torch::kFloat32);
    auto inputs        = makeSamplerInputs(logits);
    auto process_error = proc->process(inputs, 0, 1);
    ASSERT_FALSE(process_error.has_value());

    auto values = logitsVec(logits);
    expectTokenMasked(values, kA);
    expectTokenAllowed(values, kB);
    expectTokenMasked(values, kX);
}

TEST(GrammarLogitsProcessorTest, ProcessForcesEosAfterGrammarTerminates) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kA}, torch::kInt32).reshape({1, 1}), 1).has_value());
    ASSERT_FALSE(proc->updateStatus(torch::tensor({kB}, torch::kInt32).reshape({1, 1}), 1).has_value());
    EXPECT_EQ(proc->committedOutputLen().value(), 2);
    EXPECT_TRUE(matcherTerminated(*proc.matcher));

    auto logits        = torch::zeros({1, 128}, torch::kFloat32);
    auto inputs        = makeSamplerInputs(logits);
    auto process_error = proc->process(inputs, 0, 1);
    ASSERT_FALSE(process_error.has_value());

    auto values = logitsVec(logits);
    expectTokenAllowed(values, kEos);
    expectTokenMasked(values, kA);
    expectTokenMasked(values, kB);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kEos}, torch::kInt32).reshape({1, 1}), 1).has_value());
    EXPECT_EQ(proc->committedOutputLen().value(), 3);
    EXPECT_FALSE(proc.matcher->finished());

    auto next_logits = torch::zeros({1, 128}, torch::kFloat32);
    auto next_inputs = makeSamplerInputs(next_logits);
    ASSERT_FALSE(proc->process(next_inputs, 0, 1).has_value());
    auto next_values = logitsVec(next_logits);
    expectTokenAllowed(next_values, kEos);
    expectTokenMasked(next_values, kA);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kEos}, torch::kInt32).reshape({1, 1}), 1).has_value());
    EXPECT_EQ(proc->committedOutputLen().value(), 4);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 2);
}

TEST(GrammarLogitsProcessorTest, ProcessRejectsOutOfVocabEosAfterGrammarTerminates) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(backend, {"regex", "ab"}, /*eos_token_id=*/128);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kA, kB}, torch::kInt32).reshape({1, 2}), 2).has_value());
    ASSERT_TRUE(matcherTerminated(*proc.matcher));

    auto logits = torch::zeros({1, 128}, torch::kFloat32);
    auto error  = proc->process(makeSamplerInputs(logits), 0, 1);

    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(error->code(), ErrorCode::GRAMMAR_EOS_OUT_OF_VOCAB);
    EXPECT_NE(error->ToString().find("eos_token_id (128)"), std::string::npos);
    EXPECT_NE(error->ToString().find("vocab=128"), std::string::npos);
}

TEST(GrammarLogitsProcessorTest, UpdateStatusReportsInvalidCommittedToken) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    auto error = proc->updateStatus(torch::tensor({kX}, torch::kInt32).reshape({1, 1}), 1);

    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(error->code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
    EXPECT_EQ(proc->committedOutputLen().value(), 0);
}

TEST(GrammarLogitsProcessorTest, UpdateStatusRollsBackEntireRejectedBatch) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    auto initial_logits = torch::zeros({1, 128}, torch::kFloat32);
    ASSERT_FALSE(proc->process(makeSamplerInputs(initial_logits), 0, 1).has_value());
    expectTokenAllowed(logitsVec(initial_logits), kA);
    expectTokenMasked(logitsVec(initial_logits), kB);

    auto error = proc->updateStatus(torch::tensor({kA, kX}, torch::kInt32).reshape({1, 2}), 2);

    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(error->code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
    EXPECT_EQ(proc->committedOutputLen().value(), 0);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 0);

    // Both matcher state and the cached mask still describe the pre-commit state.
    auto logits_after_rollback = torch::zeros({1, 128}, torch::kFloat32);
    ASSERT_FALSE(proc->process(makeSamplerInputs(logits_after_rollback), 0, 1).has_value());
    expectTokenAllowed(logitsVec(logits_after_rollback), kA);
    expectTokenMasked(logitsVec(logits_after_rollback), kB);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kA}, torch::kInt32).reshape({1, 1}), 1).has_value());
    EXPECT_EQ(proc->committedOutputLen().value(), 1);
}

// XGrammar rejects a pure self-reference during compilation. Invalid user
// schemas must fail closed before a matcher or decode mask is installed.
TEST(GrammarLogitsProcessorTest, DegenerateSelfReferenceIsRejectedAtCompile) {
    auto backend = makeBackend(/*terminate_without_stop_token=*/false);
    ASSERT_TRUE(backend);
    auto matcher = backend->createMatcherFromKey({"json", R"json({
  "$ref": "#/definitions/Self",
  "definitions": {
    "Self": {"$ref": "#/definitions/Self"}
  }
})json"});
    ASSERT_FALSE(matcher.ok());
    EXPECT_NE(matcher.status().ToString().find("Circular $ref chain with no schema content"), std::string::npos);
}

// regex "ab": legal sequence is 'a' then 'b'. A fully-legal draft chain should
// return cap == propose_step with each row constraining to the expected token.
TEST(GrammarLogitsProcessorTest, AcceptsLegalDraftChain) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kA, kB};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    const int cap = expectCapOk(proc->prepareSpeculative(req));
    EXPECT_EQ(cap, propose_step) << "every draft token is grammar-legal";
    EXPECT_TRUE(rowAllows(bm, words, 0, kA)) << "row 0 must allow 'a'";
    EXPECT_FALSE(rowAllows(bm, words, 0, kB)) << "row 0 must NOT allow 'b' at the start";
    EXPECT_TRUE(rowAllows(bm, words, 1, kB)) << "row 1 (after 'a') must allow 'b'";
}

TEST(GrammarLogitsProcessorTest, SpecVerifyKeepsAllTrueXGrammarRowsUnconstrained) {
    auto backend = makeBackend(/*terminate_without_stop_token=*/false);
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(backend, {"structural_tag", makeUnboundedAnyTextStructuralTag()});

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kA, kX};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), propose_step);
    for (int row = 0; row <= propose_step; ++row) {
        EXPECT_TRUE(rowAllows(bm, words, row, kA));
        EXPECT_TRUE(rowAllows(bm, words, row, kX));
    }
}

// A draft token that violates the grammar caps at that offset.
TEST(GrammarLogitsProcessorTest, CapsAtFirstIllegalDraftToken) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kA, kX};  // 'a' ok, then 'x' illegal (expected 'b')

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    const int cap = expectCapOk(proc->prepareSpeculative(req));
    EXPECT_EQ(cap, 1) << "draft[1]='x' is illegal after 'a', so cap == 1";
}

// Regression for the terminated-matcher guard: once the grammar terminates
// (after "ab"), verify must stop with cap == 2 and must NOT call acceptToken on
// the already-terminated matcher for trailing draft tokens (including EOS).
TEST(GrammarLogitsProcessorTest, TerminatedMatcherLeavesAllowAllWithoutCrash) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    const int            propose_step = 3;  // one past the grammar's natural end
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words,
                            SpecLogitsProcessorRequest::kBitmaskAllowAll);
    std::vector<int32_t> draft{kA, kB, kA, kB};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    int cap = 0;
    ASSERT_NO_THROW({
        auto cap_or = proc->prepareSpeculative(req);
        ASSERT_TRUE(cap_or.ok()) << cap_or.status().ToString();
        cap = cap_or.value();
    });
    EXPECT_EQ(cap, 2) << "grammar completes after 'ab'; trailing draft must not advance matcher";
    EXPECT_FALSE(matcherTerminated(*proc.matcher)) << "provisional accepts must roll back committed matcher state";
    // Unfilled rows stay at allow-all (init + fill_row never reached offset 2+).
    EXPECT_TRUE(rowAllows(bm, words, 3, kX));
}

TEST(GrammarLogitsProcessorTest, VerifyCapStopsWhenDraftContinuesWithEos) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    const int            propose_step = 3;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kA, kB, kEos, kX};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    const int cap = expectCapOk(proc->prepareSpeculative(req));
    EXPECT_EQ(cap, 2);
    EXPECT_FALSE(matcherTerminated(*proc.matcher));
}

TEST(GrammarLogitsProcessorTest, VerifyCapZeroWhenGrammarAlreadyComplete) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    ASSERT_TRUE(acceptMatcherToken(*proc.matcher, kA));
    ASSERT_TRUE(acceptMatcherToken(*proc.matcher, kB));
    EXPECT_TRUE(matcherTerminated(*proc.matcher));

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kX, kX, kX};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), 0);
    EXPECT_TRUE(matcherTerminated(*proc.matcher));
}

TEST(GrammarLogitsProcessorTest, SpecVerifyCountsEosCommittedAcrossTerminatedRounds) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kA, kB}, torch::kInt32).reshape({1, 2}), 2).has_value());
    ASSERT_TRUE(matcherTerminated(*proc.matcher));
    ASSERT_EQ(proc->committedOutputLen().value(), 2);

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kX, kX};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), 0);
    EXPECT_TRUE(rowAllows(bm, words, 0, kEos));
    EXPECT_FALSE(rowAllows(bm, words, 0, kX));
    ASSERT_FALSE(proc->updateStatus(torch::tensor({kEos}, torch::kInt32).reshape({1, 1}), 1).has_value());
    EXPECT_EQ(proc->committedOutputLen().value(), 3);

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), 0);
    ASSERT_FALSE(proc->updateStatus(torch::tensor({kEos}, torch::kInt32).reshape({1, 1}), 1).has_value());
    EXPECT_EQ(proc->committedOutputLen().value(), 4);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 2);
}

// prepareSpeculative must leave the matcher's committed state unchanged
// (it rolls back any provisional accepts): a second identical call yields the
// same cap.
TEST(GrammarLogitsProcessorTest, RollsBackProvisionalAccepts) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kA, kB};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    const int64_t committed_matcher_len = proc.matcher->numAcceptedTokens();
    const int     r1                    = expectCapOk(proc->prepareSpeculative(req));
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), committed_matcher_len);
    const int r2 = expectCapOk(proc->prepareSpeculative(req));
    EXPECT_EQ(r1, r2) << "state must be unchanged across calls (rollback)";
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), committed_matcher_len);
    EXPECT_EQ(proc->committedOutputLen().value(), 0);
}

TEST(GrammarLogitsProcessorTest, VerifyCapIsDraftRejectIndex) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> bad_draft{kX, kB};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = bad_draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), 0);
}

TEST(GrammarLogitsProcessorTest, SpecVerifyRejectsGrammarVocabExceedingModelVocabInSameBitmaskWord) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");

    const int            propose_step = 1;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(127);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kA};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 127;

    auto cap_or = proc->prepareSpeculative(req);
    ASSERT_FALSE(cap_or.ok());
    EXPECT_EQ(cap_or.status().code(), ErrorCode::GRAMMAR_VOCAB_EXCEEDS_MODEL_VOCAB);
    EXPECT_TRUE(rowAllows(bm, words, 0, kEos));
    EXPECT_FALSE(rowAllows(bm, words, 0, kA));
}

TEST(GrammarLogitsProcessorTest, SpecVerifyRejectsEosOutsideModelVocabInSameBitmaskWord) {
    auto backend = makeBackend(/*terminate_without_stop_token=*/true, /*vocab_size=*/127);
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(backend, {"regex", "ab"}, /*eos_token_id=*/127);

    const size_t         words = SpecLogitsProcessorRequest::bitmaskWordCount(127);
    std::vector<int32_t> bm(2 * words, 0);
    std::vector<int32_t> draft{kA};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = 1;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 127;

    auto cap_or = proc->prepareSpeculative(req);
    ASSERT_FALSE(cap_or.ok());
    EXPECT_EQ(cap_or.status().code(), ErrorCode::GRAMMAR_EOS_OUT_OF_VOCAB);
}

TEST(GrammarLogitsProcessorTest, ClearBitmaskTokenRangeClearsFullWordsAndEdges) {
    const size_t         words = SpecLogitsProcessorRequest::bitmaskWordCount(96);
    std::vector<int32_t> bm(words, SpecLogitsProcessorRequest::kBitmaskAllowAll);

    clearBitmaskTokenRange(bm.data(), words, 35, 70);

    EXPECT_TRUE(rowAllows(bm, words, 0, 34));
    EXPECT_FALSE(rowAllows(bm, words, 0, 35));
    EXPECT_FALSE(rowAllows(bm, words, 0, 63));
    EXPECT_FALSE(rowAllows(bm, words, 0, 64));
    EXPECT_FALSE(rowAllows(bm, words, 0, 69));
    EXPECT_TRUE(rowAllows(bm, words, 0, 70));
}

// The grammar vocab (128) may be a strict prefix of the model vocab (160). Every
// verify row must mask the [grammar_vocab, model_vocab) tail, including the rows
// produced after a draft token was provisionally accepted, so a draft token that
// xgrammar never saw can never be accepted by the packed bitmask.
TEST(GrammarLogitsProcessorTest, SpecVerifyMasksModelVocabTailBeyondGrammarVocab) {
    auto backend = makeBackend(/*terminate_without_stop_token=*/false);
    ASSERT_TRUE(backend);
    auto proc = makeProcessor(backend, "ab");
    ASSERT_TRUE(proc.proc);

    const int            propose_step = 1;
    const size_t         model_vocab  = 160;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(model_vocab);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kA};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = model_vocab;

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), propose_step);

    EXPECT_TRUE(rowAllows(bm, words, 0, kA));
    EXPECT_FALSE(rowAllows(bm, words, 0, 128));
    EXPECT_FALSE(rowAllows(bm, words, 0, 159));

    EXPECT_TRUE(rowAllows(bm, words, 1, kB));
    EXPECT_FALSE(rowAllows(bm, words, 1, 128));
    EXPECT_FALSE(rowAllows(bm, words, 1, 159));

    EXPECT_EQ(proc->committedOutputLen().value(), 0);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 0);
}

TEST(GrammarLogitsProcessorTest, StructuralTagReasoningBudgetForcesEndAndFinalGrammar) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(backend, {"structural_tag", makeReasoningStructuralTag(/*budget=*/1)});

    const int            propose_step = 3;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kX, kZ, kA};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    const int cap = expectCapOk(proc->prepareSpeculative(req));
    EXPECT_EQ(cap, propose_step);

    // Before budget is consumed, xgrammar permits ordinary think content.
    EXPECT_TRUE(rowAllows(bm, words, 0, kX));

    // After one think token, AnyTextFormat(max_tokens=1) suppresses body tokens
    // and forces the structural tag end string.
    EXPECT_TRUE(rowAllows(bm, words, 1, kZ));
    EXPECT_FALSE(rowAllows(bm, words, 1, kX));
    EXPECT_FALSE(rowAllows(bm, words, 1, kA));

    // Once the end string is accepted, the final regex grammar owns the mask.
    EXPECT_TRUE(rowAllows(bm, words, 2, kA));
    EXPECT_FALSE(rowAllows(bm, words, 2, kB));

    EXPECT_EQ(proc->committedOutputLen().value(), 0);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 0);
}

TEST(GrammarLogitsProcessorTest, StructuralTagReasoningBudgetForcesTokenEndAndFinalGrammar) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc =
        makeProcessorFromKey(backend, {"structural_tag", makeReasoningStructuralTagWithTokenEnd(/*budget=*/1, kZ)});

    const int            propose_step = 3;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kX, kZ, kA};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = 128;

    const int cap = expectCapOk(proc->prepareSpeculative(req));
    EXPECT_EQ(cap, propose_step);

    EXPECT_TRUE(rowAllows(bm, words, 0, kX));
    EXPECT_TRUE(rowAllows(bm, words, 1, kZ));
    EXPECT_FALSE(rowAllows(bm, words, 1, kX));
    EXPECT_FALSE(rowAllows(bm, words, 1, kA));
    EXPECT_TRUE(rowAllows(bm, words, 2, kA));
    EXPECT_FALSE(rowAllows(bm, words, 2, kB));

    EXPECT_EQ(proc->committedOutputLen().value(), 0);
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 0);
}

namespace {

// Minimal vocab where a dedicated closing token (id 3 = `</end>`) coexists
// with BPE byte fragments (`<`, `/`, `</`, `end`, `>`, `</end`) that must be
// masked once `max_tokens` expires.
constexpr int kBudgetEos        = 0;
constexpr int kBudgetEnd        = 3;
constexpr int kBudgetBodyStart  = 4;
constexpr int kBudgetLt         = 14;
constexpr int kBudgetSlash      = 15;
constexpr int kBudgetLtSlash    = 16;
constexpr int kBudgetPartialEnd = 20;
constexpr int kBudgetLBrace     = 23;
constexpr int kBudgetRBrace     = 24;
constexpr int kBudgetJsonField  = 25;
constexpr int kBudgetVocabSize  = 26;

xgrammar::TokenizerInfo makeBudgetTokenizerInfo() {
    std::vector<std::string> vocab = {
        "<eos>",    // 0 (stop)
        "<term>",   // 1
        "<open>",   // 2
        "</end>",   // 3
        "We",       // 4
        " need",    // 5
        " answer",  // 6
        " in",      // 7
        " detail",  // 8
        ".",        // 9
        " User",    // 10
        " asks",    // 11
        " about",   // 12
        " items",   // 13
        "<",        // 14
        "/",        // 15
        "</",       // 16
        "end",      // 17
        ">",        // 18
        "end>",     // 19
        "</end",    // 20
        "\n",       // 21
        "\n\n",     // 22
        "{",        // 23
        "}",        // 24
        "\"a\":1",  // 25
    };
    return xgrammar::TokenizerInfo(vocab,
                                   xgrammar::VocabType::RAW,
                                   static_cast<int>(vocab.size()),
                                   /*stop_token_ids=*/std::vector<int32_t>{kBudgetEos});
}

std::shared_ptr<XGrammarBackend> makeBudgetBackend(bool terminate_without_stop_token = false) {
    return XGrammarBackend::create(makeBudgetTokenizerInfo().SerializeJSON(),
                                   grammarConfig(terminate_without_stop_token));
}

std::string makeAnyTokensBudgetStructuralTag(int budget, const std::string& final_node_json) {
    return R"({"type":"structural_tag","format":{"type":"sequence","elements":[)"
           R"({"type":"tag","begin":"","content":{"type":"any_tokens","max_tokens":)"
           + std::to_string(budget) + R"(},"end":{"type":"token","token":)" + std::to_string(kBudgetEnd) + R"(}},)"
           + final_node_json + R"(]}})";
}

}  // namespace

// Speculative verification calls fillBitmask + provisional acceptToken + rollback,
// clearing XGrammar's internal pending-budget flag. Subsequent committed updates
// crossing max_tokens must continue enforcing the budget via RtpGrammarMatcher.
TEST(GrammarLogitsProcessorTest, SpeculativeRollbackThenMultiTokenCommitEnforcesTokenBudget) {
    const std::vector<std::pair<std::string, bool>> cases = {
        {R"({"type":"json_schema","json_schema":{"type":"object"}})", true},
        {R"({"type":"any_text"})", false},
    };

    for (const auto& [final_node_json, is_json] : cases) {
        SCOPED_TRACE(final_node_json);
        auto backend = makeBudgetBackend(/*terminate_without_stop_token=*/is_json);
        ASSERT_TRUE(backend);
        auto proc = makeProcessorFromKey(
            backend, {"structural_tag", makeAnyTokensBudgetStructuralTag(/*budget=*/10, final_node_json)});
        ASSERT_TRUE(proc.proc);

        const int    propose_step = 2;
        const size_t words        = SpecLogitsProcessorRequest::bitmaskWordCount(kBudgetVocabSize);

        auto run_spec = [&](const std::vector<int32_t>& draft, std::vector<int32_t>& bm) -> int {
            bm.assign(static_cast<size_t>(propose_step + 1) * words, 0);
            SpecLogitsProcessorRequest req;
            req.draft_tokens       = draft.data();
            req.propose_step       = propose_step;
            req.bitmask_cpu_out    = bm.data();
            req.bitmask_size_int32 = words;
            req.vocab_size         = kBudgetVocabSize;
            return expectCapOk(proc->prepareSpeculative(req));
        };

        std::vector<int32_t> bm;
        EXPECT_EQ(run_spec({4, 5}, bm), 2);
        ASSERT_FALSE(proc->updateStatus(torch::tensor({4, 5, 6, 7}, torch::kInt32).reshape({1, 4}), 4).has_value());

        EXPECT_EQ(run_spec({8, 9}, bm), 2);
        ASSERT_FALSE(proc->updateStatus(torch::tensor({8, 9, 10, 11}, torch::kInt32).reshape({1, 4}), 4).has_value());

        EXPECT_EQ(run_spec({12, 13}, bm), 2);
        EXPECT_TRUE(rowAllows(bm, words, 2, kBudgetEnd));
        EXPECT_FALSE(rowAllows(bm, words, 2, kBudgetLt));
        EXPECT_FALSE(rowAllows(bm, words, 2, kBudgetSlash));
        EXPECT_FALSE(rowAllows(bm, words, 2, kBudgetLtSlash));
        EXPECT_FALSE(rowAllows(bm, words, 2, kBudgetPartialEnd));
        EXPECT_FALSE(rowAllows(bm, words, 2, kBudgetBodyStart));

        ASSERT_FALSE(
            proc->updateStatus(torch::tensor({12, 13, kBudgetEnd}, torch::kInt32).reshape({1, 3}), 3).has_value());

        if (is_json) {
            EXPECT_EQ(run_spec({kBudgetLBrace, kBudgetJsonField}, bm), 2);
            EXPECT_TRUE(rowAllows(bm, words, 0, kBudgetLBrace));
            EXPECT_FALSE(rowAllows(bm, words, 0, kBudgetEnd));
            EXPECT_FALSE(rowAllows(bm, words, 0, kBudgetBodyStart));
            ASSERT_FALSE(
                proc->updateStatus(
                        torch::tensor({kBudgetLBrace, kBudgetJsonField, kBudgetRBrace}, torch::kInt32).reshape({1, 3}),
                        3)
                    .has_value());
            EXPECT_TRUE(matcherTerminated(*proc.matcher));
        } else {
            EXPECT_EQ(run_spec({kBudgetBodyStart, kBudgetBodyStart + 1}, bm), 2);
            EXPECT_TRUE(rowAllows(bm, words, 0, kBudgetBodyStart));
            EXPECT_TRUE(rowAllows(bm, words, 0, kBudgetBodyStart + 1));
            EXPECT_TRUE(rowAllows(bm, words, 0, kBudgetEos));
        }
    }
}

TEST(GrammarLogitsProcessorTest, SpeculativeRollbackThenSingleTokenCommitAtExactBudgetBoundary) {
    auto backend = makeBudgetBackend(/*terminate_without_stop_token=*/true);
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(
        backend,
        {"structural_tag",
         makeAnyTokensBudgetStructuralTag(/*budget=*/2, R"({"type":"json_schema","json_schema":{"type":"object"}})")});
    ASSERT_TRUE(proc.proc);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({4, 5}, torch::kInt32).reshape({1, 2}), 2).has_value());

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(kBudgetVocabSize);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kBudgetEnd, kBudgetLBrace};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = kBudgetVocabSize;

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), 2);
    EXPECT_TRUE(rowAllows(bm, words, 0, kBudgetEnd));
    EXPECT_FALSE(rowAllows(bm, words, 0, kBudgetBodyStart));
    EXPECT_TRUE(rowAllows(bm, words, 1, kBudgetLBrace));
    EXPECT_FALSE(rowAllows(bm, words, 1, kBudgetEnd));

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kBudgetEnd}, torch::kInt32).reshape({1, 1}), 1).has_value());

    auto logits = torch::zeros({1, kBudgetVocabSize}, torch::kFloat32);
    ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
    auto values = logitsVec(logits);
    expectTokenAllowed(values, kBudgetLBrace);
    expectTokenMasked(values, kBudgetEnd);
    expectTokenMasked(values, kBudgetBodyStart);
}

TEST(GrammarLogitsProcessorTest, ZeroBudgetAndCommitRollbackPreserveBudgetEnforcement) {
    auto backend = makeBudgetBackend(/*terminate_without_stop_token=*/true);
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(
        backend,
        {"structural_tag",
         makeAnyTokensBudgetStructuralTag(/*budget=*/0, R"({"type":"json_schema","json_schema":{"type":"object"}})")});
    ASSERT_TRUE(proc.proc);

    const int            propose_step = 2;
    const size_t         words        = SpecLogitsProcessorRequest::bitmaskWordCount(kBudgetVocabSize);
    std::vector<int32_t> bm(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{kBudgetEnd, kBudgetLBrace};

    SpecLogitsProcessorRequest req;
    req.draft_tokens       = draft.data();
    req.propose_step       = propose_step;
    req.bitmask_cpu_out    = bm.data();
    req.bitmask_size_int32 = words;
    req.vocab_size         = kBudgetVocabSize;

    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(req)), 2);
    EXPECT_TRUE(rowAllows(bm, words, 0, kBudgetEnd));
    EXPECT_FALSE(rowAllows(bm, words, 0, kBudgetBodyStart));

    auto err = proc->updateStatus(torch::tensor({kBudgetEnd, kBudgetBodyStart}, torch::kInt32).reshape({1, 2}), 2);
    ASSERT_TRUE(err.has_value());
    EXPECT_EQ(err->code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
    EXPECT_EQ(proc->committedOutputLen().value(), 0);

    ASSERT_FALSE(
        proc->updateStatus(torch::tensor({kBudgetEnd, kBudgetLBrace}, torch::kInt32).reshape({1, 2}), 2).has_value());
    auto logits = torch::zeros({1, kBudgetVocabSize}, torch::kFloat32);
    ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
    auto values = logitsVec(logits);
    expectTokenAllowed(values, kBudgetRBrace);
    expectTokenAllowed(values, kBudgetJsonField);
    expectTokenMasked(values, kBudgetEnd);
}

TEST(GrammarLogitsProcessorTest, K3ThinkingBudgetForcesFullXtmlTransitionBeforeFinalGrammar) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto proc = makeProcessorFromKey(backend, {"structural_tag", makeK3ReasoningStructuralTag(/*budget=*/1)});
    ASSERT_TRUE(proc.proc);

    auto reasoning_logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    ASSERT_FALSE(proc->process(makeSamplerInputs(reasoning_logits), 0, 1).has_value());
    EXPECT_FLOAT_EQ(logitsVec(reasoning_logits)[kX], 0.0f);
    expectTokenMasked(logitsVec(reasoning_logits), kEos);

    ASSERT_FALSE(proc->updateStatus(torch::tensor({kX}, torch::kInt32).reshape({1, 1}), 1).has_value());

    // Speculative verification must see each character of the boundary, but
    // leave the committed matcher at the preceding reasoning token.
    constexpr int propose_step = 2;
    const size_t  words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bitmask(static_cast<size_t>(propose_step + 1) * words, 0);
    std::vector<int32_t> draft{'<', '|'};
    SpecLogitsProcessorRequest request;
    request.draft_tokens       = draft.data();
    request.propose_step       = propose_step;
    request.bitmask_cpu_out    = bitmask.data();
    request.bitmask_size_int32 = words;
    request.vocab_size         = 128;
    EXPECT_EQ(expectCapOk(proc->prepareSpeculative(request)), propose_step);
    EXPECT_TRUE(rowAllows(bitmask, words, 0, '<'));
    EXPECT_TRUE(rowAllows(bitmask, words, 1, '|'));
    EXPECT_TRUE(rowAllows(bitmask, words, 2, 'c'));
    EXPECT_FALSE(rowAllows(bitmask, words, 0, kEos));
    EXPECT_FALSE(rowAllows(bitmask, words, 1, kEos));
    EXPECT_EQ(proc.matcher->numAcceptedTokens(), 1);

    for (const char token : std::string(kK3ThinkToResponse)) {
        auto logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        ASSERT_FALSE(proc->process(makeSamplerInputs(logits), 0, 1).has_value());
        const auto values = logitsVec(logits);
        expectTokenAllowed(values, static_cast<unsigned char>(token));
        expectTokenMasked(values, kX);
        expectTokenMasked(values, kEos);
        ASSERT_FALSE(proc->updateStatus(
            torch::tensor({static_cast<int32_t>(token)}, torch::kInt32).reshape({1, 1}), 1).has_value());
    }

    auto final_logits = torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    ASSERT_FALSE(proc->process(makeSamplerInputs(final_logits), 0, 1).has_value());
    expectTokenAllowed(logitsVec(final_logits), kA);
    expectTokenMasked(logitsVec(final_logits), kX);
    expectTokenMasked(logitsVec(final_logits), kEos);
}

TEST(GrammarLogitsProcessorTest, K3SpeculativeFullXtmlTransitionMatchesSequentialCommit) {
    auto backend = makeBackend();
    ASSERT_TRUE(backend);
    auto speculative = makeProcessorFromKey(backend, {"structural_tag", makeK3ReasoningStructuralTag(/*budget=*/1)});
    auto sequential  = makeProcessorFromKey(backend, {"structural_tag", makeK3ReasoningStructuralTag(/*budget=*/1)});
    ASSERT_TRUE(speculative.proc);
    ASSERT_TRUE(sequential.proc);

    const auto think_token = torch::tensor({kX}, torch::kInt32).reshape({1, 1});
    ASSERT_FALSE(speculative->updateStatus(think_token, 1).has_value());
    ASSERT_FALSE(sequential->updateStatus(think_token, 1).has_value());

    std::vector<int32_t> proposal;
    for (const unsigned char token : std::string(kK3ThinkToResponse)) {
        proposal.push_back(token);
    }
    proposal.push_back(kA);
    const int    propose_step = static_cast<int>(proposal.size());
    const size_t words        = SpecLogitsProcessorRequest::bitmaskWordCount(128);
    std::vector<int32_t> bitmask(static_cast<size_t>(propose_step + 1) * words, 0);
    SpecLogitsProcessorRequest request;
    request.draft_tokens       = proposal.data();
    request.propose_step       = propose_step;
    request.bitmask_cpu_out    = bitmask.data();
    request.bitmask_size_int32 = words;
    request.vocab_size         = 128;

    EXPECT_EQ(expectCapOk(speculative->prepareSpeculative(request)), propose_step);
    for (int row = 0; row < propose_step; ++row) {
        EXPECT_TRUE(rowAllows(bitmask, words, row, proposal[row])) << "proposal row " << row;
        EXPECT_FALSE(rowAllows(bitmask, words, row, kEos)) << "EOS before final grammar token at row " << row;
    }
    EXPECT_TRUE(rowAllows(bitmask, words, propose_step, kEos));
    EXPECT_FALSE(rowAllows(bitmask, words, propose_step, kX));
    EXPECT_EQ(speculative.matcher->numAcceptedTokens(), 1) << "proposal must not commit matcher state";

    auto committed = torch::tensor(proposal, torch::kInt32).reshape({1, propose_step});
    ASSERT_FALSE(speculative->updateStatus(committed, propose_step).has_value());
    for (int32_t token : proposal) {
        ASSERT_FALSE(sequential->updateStatus(torch::tensor({token}, torch::kInt32).reshape({1, 1}), 1).has_value());
    }

    EXPECT_EQ(speculative->committedOutputLen(), sequential->committedOutputLen());
    EXPECT_EQ(speculative.matcher->numAcceptedTokens(), sequential.matcher->numAcceptedTokens());
    auto speculative_logits =
        torch::zeros({1, 128}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto sequential_logits  = torch::zeros_like(speculative_logits);
    ASSERT_FALSE(speculative->process(makeSamplerInputs(speculative_logits), 0, 1).has_value());
    ASSERT_FALSE(sequential->process(makeSamplerInputs(sequential_logits), 0, 1).has_value());
    EXPECT_EQ(logitsVec(speculative_logits), logitsVec(sequential_logits));
    expectTokenAllowed(logitsVec(speculative_logits), kEos);
    expectTokenMasked(logitsVec(speculative_logits), kX);
}

}  // namespace rtp_llm
