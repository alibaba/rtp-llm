#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"

#include <limits>
#include <gtest/gtest.h>
#include <torch/all.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

namespace rtp_llm {
namespace speculative {
namespace {

TEST(FastTopKSamplerTest, TopKOneReturnsArgmaxWithPointMassProbability) {
    FastTopKSampler sampler;
    auto            logits = torch::tensor({{1.0f, 2.0f, 5.0f, 3.0f}});
    auto            out    = sampler.forward(logits, 1);

    ASSERT_EQ(out.token_ids.dim(), 2);
    ASSERT_EQ(out.token_ids.size(0), 1);
    ASSERT_EQ(out.token_ids.size(1), 1);
    EXPECT_EQ(out.token_ids.scalar_type(), torch::kInt32);
    EXPECT_EQ(out.token_ids[0][0].item<int64_t>(), 2);
    EXPECT_TRUE(torch::equal(out.all_probs, torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}})));
}

TEST(FastTopKSamplerTest, TopKGreaterThanOneReturnsTopKIndices) {
    FastTopKSampler sampler;
    auto            logits = torch::tensor({{1.0f, 2.0f, 5.0f, 3.0f}});
    auto            out    = sampler.forward(logits, 2);

    ASSERT_EQ(out.token_ids.dim(), 2);
    ASSERT_EQ(out.token_ids.size(0), 1);
    ASSERT_EQ(out.token_ids.size(1), 2);
    EXPECT_EQ(out.token_ids.scalar_type(), torch::kInt32);
    // softmax preserves ordering: indices 2 (5.0) then 3 (3.0).
    EXPECT_EQ(out.token_ids[0][0].item<int64_t>(), 2);
    EXPECT_EQ(out.token_ids[0][1].item<int64_t>(), 3);
}

TEST(FastTopKSamplerTest, PointMassModeSkipsAllProbsAndMatchesTorchArgmax) {
    FastTopKSampler sampler(torch::Tensor(), /*materialize_all_probs=*/false);
    const auto      cuda_dev = torch::kCUDA;

    for (const auto dtype : {torch::kBFloat16, torch::kHalf, torch::kFloat32}) {
        for (const int64_t rows : {0, 1, 5, 26}) {
            for (const int64_t vocab : {7, 64, 4095, 4096, 4097, 62080}) {
                SCOPED_TRACE(testing::Message() << "dtype=" << dtype << " rows=" << rows << " vocab=" << vocab);
                auto logits = torch::randn({rows, vocab}, torch::TensorOptions().dtype(dtype).device(cuda_dev));
                if (rows > 0 && vocab >= 7) {
                    // Explicit tie-break and tail checks in row 0.
                    logits[0][2]         = 50.0f;
                    logits[0][5]         = 50.0f;
                    logits[0][vocab - 1] = (rows % 2 == 1) ? 100.0f : 10.0f;
                }
                auto out = sampler.forward(logits, 1);
                EXPECT_FALSE(out.all_probs.defined());
                EXPECT_TRUE(out.token_ids_are_point_mass);
                EXPECT_EQ(out.token_ids.scalar_type(), torch::kInt32);
                EXPECT_TRUE(out.token_ids.is_cuda());
                EXPECT_EQ(out.token_ids.sizes(), (torch::IntArrayRef{rows, 1}));
                if (rows > 0) {
                    auto expected = torch::argmax(logits, -1, true).to(torch::kInt32);
                    EXPECT_TRUE(torch::equal(out.token_ids, expected));
                }
            }
        }
    }

    // All -inf and all-negative rows must match torch::argmax.
    auto all_ninf = torch::full({2, 8192}, -std::numeric_limits<float>::infinity(), torch::TensorOptions().dtype(torch::kBFloat16).device(cuda_dev));
    auto ninf_out = sampler.forward(all_ninf, 1);
    EXPECT_TRUE(torch::equal(ninf_out.token_ids.cpu(), torch::zeros({2, 1}, torch::kInt32)));

    auto all_neg = torch::tensor({{-5.0f, -2.0f, -8.0f, -2.0f, -9.0f, -3.0f, -4.0f},
                                  {-10.0f, -9.0f, -8.0f, -7.0f, -6.0f, -5.0f, -1.5f}},
                                 torch::TensorOptions().dtype(torch::kBFloat16).device(cuda_dev));
    auto neg_out = sampler.forward(all_neg, 1);
    EXPECT_TRUE(torch::equal(neg_out.token_ids.cpu(), torch::tensor({{1}, {6}}, torch::kInt32)));

    // Draft-to-target mapping works natively on CUDA int32 token_ids.
    auto            d2t = torch::tensor({100, 200, 300, 400}, torch::TensorOptions().dtype(torch::kInt64).device(cuda_dev));
    FastTopKSampler mapped_sampler(d2t, /*materialize_all_probs=*/false);
    auto            mapped_logits = torch::tensor({{1.0f, 9.0f, 3.0f, 2.0f}, {5.0f, 5.0f, 2.0f, 1.0f}},
                                                  torch::TensorOptions().dtype(torch::kBFloat16).device(cuda_dev));
    auto            mapped_out    = mapped_sampler.forward(mapped_logits, 1);
    EXPECT_FALSE(mapped_out.all_probs.defined());
    EXPECT_TRUE(mapped_out.token_ids_are_point_mass);
    EXPECT_EQ(mapped_out.token_ids.scalar_type(), torch::kInt32);
    EXPECT_TRUE(torch::equal(mapped_out.token_ids.cpu(), torch::tensor({{200}, {100}}, torch::kInt32)));
}

TEST(ExecRejectionSamplingTest, FixedCandidatesUseTargetAcceptanceAndResidualDistribution) {
    constexpr int64_t batch  = 7;
    constexpr int64_t width  = 4;
    const auto        i32    = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    const auto        f32    = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
    auto              drafts = torch::ones({batch, width - 1}, i32);
    auto              targets =
        torch::tensor({1, 1, 2, 3, 2, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3, 1, 1, 1, 3}, i32)
            .reshape({batch * width, 1});
    auto probs = torch::zeros({batch, width, 4}, f32);
    probs.select(2, 1).fill_(1);
    auto uniforms = torch::full({batch, width}, 0.1, f32);
    /** Q(candidate)=1. P(candidate)=.25, so u=.1 accepts and u=.5 rejects. */
    for (int64_t row : {3, 4, 5}) {
        probs[row][0].copy_(torch::tensor({0.f, .25f, .50f, .25f}, f32));
    }
    uniforms[4][0] = .5;
    uniforms[5][0] = .5;
    uniforms[4][1] = .5;                                          // Residual CDF: token 2 has mass 2/3.
    uniforms[5][1] = .9;                                          // Token 3 has the remaining 1/3.
    probs[6][0].copy_(torch::tensor({0.f, 0.f, 1.f, 0.f}, f32));  // Processor-masked candidate.
    auto stochastic = torch::tensor({false, false, false, true, true, true, true},
                                    torch::TensorOptions(torch::kBool).device(torch::kCUDA));
    auto output     = torch::full({batch, width}, -7, i32);
    auto lengths    = torch::zeros({batch}, i32);
    execRejectionSampling({{}, drafts, uniforms, probs, targets, output, lengths, stochastic, true});
    EXPECT_TRUE(torch::equal(lengths.cpu(), torch::tensor({3, 1, 4, 4, 1, 1, 1}, torch::kInt32)));
    const std::vector<std::vector<int32_t>> expected{{1, 1, 2}, {2}, {1, 1, 1, 3}, {1, 1, 1, 3}, {2}, {3}, {2}};
    const auto                              cpu = output.cpu();
    for (int64_t row = 0; row < batch; ++row) {
        EXPECT_TRUE(
            torch::equal(cpu[row].narrow(0, 0, expected[row].size()), torch::tensor(expected[row], torch::kInt32)))
            << "row=" << row;
    }

    /** The explicit one-hot must match the implicit path for both acceptance and residual sampling. */
    auto dense_q = torch::zeros({batch, width - 1, 4}, f32).scatter_(-1, drafts.to(torch::kLong).unsqueeze(-1), 1.f);
    auto dense_output  = torch::full_like(output, -7);
    auto dense_lengths = torch::zeros_like(lengths);
    execRejectionSampling({dense_q, drafts, uniforms, probs, targets, dense_output, dense_lengths, stochastic, false});
    EXPECT_TRUE(torch::equal(dense_output, output));
    EXPECT_TRUE(torch::equal(dense_lengths, lengths));
}

class InspectableSpeculativeSampler: public SpeculativeSampler {
public:
    using SpeculativeSampler::SpeculativeSampler;

    const torch::Tensor& mappedDraftProbs() const {
        return draft_probs_padding_buffer_;
    }
};

SpeculativeSamplingParams seededSamplingParams(int64_t batch) {
    SpeculativeSamplingParams params;
    params.do_sample    = torch::ones({batch}, torch::kBool);
    params.force_accept = torch::zeros({batch}, torch::kBool);
    for (int64_t row = 0; row < batch; ++row) {
        auto generator = torch::make_generator<at::CUDAGeneratorImpl>();
        generator.set_current_seed(100 + row);
        params.generators.push_back(generator);
    }
    return params;
}

TEST(DraftProbabilitiesTest, MapsDenseQAndReusesBufferWithoutCopyingSameVocabBatch) {
    constexpr int64_t batch     = 4;
    constexpr int64_t steps     = 2;
    const auto        f32       = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto        i64       = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto        compact_q = torch::tensor(
        {{{.1f, .9f}, {.2f, .8f}}, {{.3f, .7f}, {.4f, .6f}}, {{.5f, .5f}, {.6f, .4f}}, {{.7f, .3f}, {.8f, .2f}}}, f32);
    auto dense_q = torch::zeros({batch, steps, 4}, f32);
    dense_q.select(2, 1).copy_(compact_q.select(2, 0));
    dense_q.select(2, 3).copy_(compact_q.select(2, 1));
    SamplerOutput target;
    target.all_probs = torch::tensor({.2f, .3f, .1f, .4f}, f32).reshape({1, 1, 4}).repeat({batch, steps + 1, 1});
    target.token_ids = target.all_probs.argmax(-1).reshape({batch * (steps + 1), 1}).to(torch::kInt32);

    for (bool reduced_vocab : {false, true}) {
        SCOPED_TRACE(reduced_vocab);
        InspectableSpeculativeSampler sampler(reduced_vocab ? torch::tensor({1, 3}, i64) : torch::Tensor(), steps);
        SpeculativeSampler            reference({}, steps);
        float*                        mapped_storage = nullptr;
        for (int iteration = 0; iteration < 2; ++iteration) {
            SCOPED_TRACE(iteration);
            auto          params = seededSamplingParams(batch);
            SamplerOutput draft;
            draft.token_ids              = torch::tensor({1, 3}, torch::kInt32).reshape({1, steps}).repeat({batch, 1});
            const auto source_q          = reduced_vocab ? compact_q : dense_q;
            draft.all_probs              = iteration == 0 ? source_q.clone() : source_q.flip({0});
            const auto    expected_q     = iteration == 0 ? dense_q : dense_q.flip({0});
            const auto    input_snapshot = draft.all_probs.clone();
            const auto    input_storage  = draft.all_probs.data_ptr<float>();
            SamplerOutput expected_draft;
            expected_draft.token_ids = draft.token_ids;
            expected_draft.all_probs = expected_q;
            const auto actual        = sampler.forward(params, draft, target);
            const auto expected      = reference.forward(seededSamplingParams(batch), expected_draft, target);
            EXPECT_TRUE(torch::equal(actual.accept_tokens, expected.accept_tokens));
            EXPECT_TRUE(torch::equal(actual.accept_len, expected.accept_len));
            if (reduced_vocab) {
                EXPECT_TRUE(torch::equal(draft.all_probs, input_snapshot));
                EXPECT_TRUE(torch::equal(sampler.mappedDraftProbs(), expected_q));
                if (mapped_storage) {
                    EXPECT_EQ(sampler.mappedDraftProbs().data_ptr<float>(), mapped_storage);
                }
                mapped_storage = sampler.mappedDraftProbs().data_ptr<float>();
            } else {
                EXPECT_EQ(draft.all_probs.data_ptr<float>(), input_storage);
                EXPECT_TRUE(torch::equal(draft.all_probs, expected_q));
                EXPECT_FALSE(sampler.mappedDraftProbs().defined());
            }
        }
    }
}

TEST(DraftProbabilitiesTest, TargetVocabularyQIsUsedWithoutApplyingDraftMap) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    for (bool reduced_vocab : {true, false}) {
        SCOPED_TRACE(reduced_vocab);
        const auto    map = reduced_vocab ? torch::tensor({1, 3}, i64) : torch::tensor({2, 0, 3, 1}, i64);
        SamplerOutput draft;
        draft.token_ids = torch::tensor({reduced_vocab ? 1 : 2, 3, 0, 0}, torch::kInt32).reshape({2, 2});
        /** PP prepares both mapped model Q and handoff delta(0) in the target vocabulary. */
        draft.all_probs = torch::zeros({2, 2, 4}, f32);
        draft.all_probs[0].copy_(reduced_vocab ? torch::tensor({{0.f, .25f, 0.f, .75f}, {0.f, .5f, 0.f, .5f}}, f32) :
                                                 torch::tensor({{.2f, .4f, .1f, .3f}, {.3f, .1f, .4f, .2f}}, f32));
        draft.all_probs[1].select(1, 0).fill_(1);
        const auto    input_snapshot = draft.all_probs.clone();
        const auto    input_storage  = draft.all_probs.data_ptr<float>();
        SamplerOutput target;
        target.all_probs = torch::tensor({.1f, .2f, .3f, .4f}, f32).reshape({1, 1, 4}).repeat({2, 3, 1});
        target.token_ids = target.all_probs.argmax(-1).reshape({6, 1}).to(torch::kInt32);

        /** Row 0 accepts both candidates; row 1 rejects token 0 and samples token 2 from the residual CDF. */
        auto uniforms  = torch::full({2, 3}, .5f, f32);
        uniforms[1][0] = .9f;
        auto tokens    = torch::full({2, 3}, -7, i32);
        auto lengths   = torch::zeros({2}, i32);
        execRejectionSampling({draft.all_probs,
                               draft.token_ids.to(torch::kCUDA),
                               uniforms,
                               target.all_probs,
                               target.token_ids,
                               tokens,
                               lengths,
                               torch::ones({2}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA)),
                               false});
        EXPECT_TRUE(torch::equal(lengths.cpu(), torch::tensor({3, 1}, torch::kInt32)));
        EXPECT_TRUE(torch::equal(
            tokens.cpu(), torch::tensor({reduced_vocab ? 1 : 2, 3, 3, 2, -1, -1}, torch::kInt32).reshape({2, 3})));

        InspectableSpeculativeSampler sampler(map, 2);
        SpeculativeSampler            reference({}, 2);
        const auto                    actual   = sampler.forward(seededSamplingParams(2), draft, target);
        const auto                    expected = reference.forward(seededSamplingParams(2), draft, target);
        EXPECT_TRUE(torch::equal(actual.accept_tokens, expected.accept_tokens));
        EXPECT_TRUE(torch::equal(actual.accept_len, expected.accept_len));
        EXPECT_FALSE(sampler.mappedDraftProbs().defined());
        EXPECT_EQ(draft.all_probs.data_ptr<float>(), input_storage);
        EXPECT_TRUE(torch::equal(draft.all_probs, input_snapshot));
    }
}

TEST(DraftProbabilitiesTest, PointMassCandidatesMatchExplicitQWithoutVocabularyMapping) {
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    for (bool reduced_vocab : {false, true}) {
        SCOPED_TRACE(reduced_vocab);
        InspectableSpeculativeSampler sampler(reduced_vocab ? torch::tensor({1, 3}, i64) : torch::Tensor(), 2);
        SpeculativeSampler            reference({}, 2);
        SamplerOutput                 draft;
        /** MTP candidates are target IDs; token 0 need not be present in the draft vocabulary. */
        draft.token_ids                = torch::zeros({2, 2}, torch::kInt32);
        draft.token_ids_are_point_mass = true;
        SamplerOutput explicit_draft;
        explicit_draft.token_ids = draft.token_ids;
        explicit_draft.all_probs = torch::zeros({2, 2, 4}, f32);
        explicit_draft.all_probs.select(2, 0).fill_(1);
        SamplerOutput target;
        target.all_probs = torch::tensor({.2f, .3f, .1f, .4f}, f32).reshape({1, 1, 4}).repeat({2, 3, 1});
        target.token_ids = target.all_probs.argmax(-1).reshape({6, 1}).to(torch::kInt32);

        const auto actual   = sampler.forward(seededSamplingParams(2), draft, target);
        const auto expected = reference.forward(seededSamplingParams(2), explicit_draft, target);
        EXPECT_TRUE(torch::equal(actual.accept_tokens, expected.accept_tokens));
        EXPECT_TRUE(torch::equal(actual.accept_len, expected.accept_len));
        EXPECT_FALSE(draft.all_probs.defined());
        EXPECT_FALSE(sampler.mappedDraftProbs().defined());
    }
}

TEST(SpeculativeSamplerTest, ExplicitForceAcceptKeepsItsOverride) {
    SpeculativeSampler sampler({}, 3);
    SamplerOutput      draft;
    draft.token_ids                = torch::ones({1, 3}, torch::kInt32);
    draft.token_ids_are_point_mass = true;
    SamplerOutput target;
    target.token_ids = torch::full({4, 1}, 2, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
    target.all_probs = torch::zeros({1, 4, 4}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    target.all_probs.select(2, 2).fill_(1);
    SpeculativeSamplingParams params;
    params.do_sample    = torch::zeros({1}, torch::kBool);
    params.force_accept = torch::ones({1}, torch::kBool);
    const auto result   = sampler.forward(params, draft, target);
    EXPECT_EQ(result.accept_len.item<int32_t>(), 4);
    EXPECT_TRUE(torch::equal(result.accept_tokens.cpu(), torch::tensor({{1, 1, 1, 2}}, torch::kInt32)));
}

TEST(DFlashSamplerTest, GreedyUsesExactPointMass) {
    GenerateConfig config;
    config.do_sample = false;
    auto logits      = torch::tensor({{1.0f, 2.0f, 5.0f, 3.0f}, {5.0f, 1.0f, 0.0f, -1.0f}});
    auto q           = dflashDraftProbabilities(logits, config);
    EXPECT_TRUE(torch::equal(q, torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f}})));
    config.do_sample   = true;
    config.temperature = 0.0f;
    EXPECT_TRUE(torch::equal(q, dflashDraftProbabilities(logits, config)));
}

TEST(DFlashSamplerTest, TemperatureTopKAndNucleusMatchReferenceDistribution) {
    // Before filtering the temperature-scaled scores represent [0.4,0.3,0.2,0.1].
    auto           logits = torch::log(torch::tensor({{0.4f, 0.3f, 0.2f, 0.1f}})) * 2.0;
    GenerateConfig config;
    config.temperature = 2.0f;
    config.top_k       = 3;
    config.top_p       = 0.6f;
    // Top-k normalization gives [4/9,3/9,2/9]; nucleus retains its crossing token.
    auto q = dflashDraftProbabilities(logits, config);
    EXPECT_TRUE(torch::allclose(q, torch::tensor({{4.0f / 7, 3.0f / 7, 0.0f, 0.0f}}), 1e-5, 1e-6));
    config.top_k = 0;
    config.top_p = 1.0f;
    EXPECT_TRUE(torch::allclose(
        dflashDraftProbabilities(logits, config), torch::tensor({{0.4f, 0.3f, 0.2f, 0.1f}}), 1e-5, 1e-6));
}

TEST(DFlashSamplerTest, TinyNucleusAlwaysRetainsLargestToken) {
    GenerateConfig config;
    config.top_p = 0.001f;
    EXPECT_TRUE(torch::equal(dflashDraftProbabilities(torch::tensor({{1.0f, 2.0f, 0.0f}}), config),
                             torch::tensor({{0.0f, 1.0f, 0.0f}})));
    // Admission passes top_p = 0 through unchanged (OpenAI passthrough), so
    // it normalizes to "no nucleus cut" (top_p = 1.0) instead of throwing
    // inside the engine loop thread.
    config.top_p = 0.0f;
    auto plain = torch::tensor({{1.0f, 2.0f}});
    EXPECT_TRUE(torch::allclose(dflashDraftProbabilities(plain, config), torch::softmax(plain, -1), 1e-6, 1e-6));
}

TEST(DFlashSamplerTest, NormalizesAdmissionTolerantSamplingParameters) {
    // Admission lets unusable sampling parameters through: the repo's own
    // smoke load sends {temperature: 0, top_p: 0}, the OpenAI endpoint keeps
    // top_p = 0 / > 1 unchanged and is_positive_number accepts inf
    // temperatures. The engine loop thread must normalize all of them instead
    // of throwing; see dflashDraftProbabilities.
    auto           logits = torch::tensor({{0.0f, 1.0f, 2.0f, 3.0f}});
    GenerateConfig config;
    // Smoke-load shape: a greedy request with top_p = 0 stays an exact point mass.
    config.do_sample   = false;
    config.temperature = 0.0f;
    config.top_p       = 0.0f;
    config.top_k       = 1;
    EXPECT_TRUE(torch::equal(dflashDraftProbabilities(logits, config), torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}})));
    // Stochastic with a non-finite temperature, negative top_k and top_p > 1:
    // everything falls back to the plain softmax distribution (1.0 / 0 / 1.0).
    config.do_sample   = true;
    config.temperature = std::numeric_limits<float>::infinity();
    config.top_k       = -3;
    config.top_p       = 2.0f;
    EXPECT_TRUE(
        torch::allclose(dflashDraftProbabilities(logits, config), torch::softmax(logits, -1), 1e-6, 1e-6));
    // A denormal temperature survives the finite/positive checks but would
    // overflow scores/temperature to inf and softmax into NaN; the 1e-6 floor
    // (same as the DSpARK sanitize) keeps the distribution finite and argmax-like.
    config.temperature = std::numeric_limits<float>::denorm_min();
    config.top_k       = 0;
    config.top_p       = 1.0f;
    auto floored       = dflashDraftProbabilities(logits, config);
    EXPECT_TRUE(floored.isfinite().all().item<bool>());
    EXPECT_TRUE(torch::equal(floored, torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}})));
}

TEST(DFlashConfigTest, TypeIsDistinctAndRoundTrips) {
    EXPECT_EQ(SpeculativeExecutionConfig::from_string("dflash"), SP_TYPE_DFLASH);
    EXPECT_EQ(SpeculativeExecutionConfig::to_string(SP_TYPE_DFLASH), "dflash");
    EXPECT_NE(SP_TYPE_DSPARK, SP_TYPE_DFLASH);
    EXPECT_TRUE(isBlockDraftType(SP_TYPE_DFLASH));
    EXPECT_TRUE(isBlockDraftType(SP_TYPE_DSPARK));
    EXPECT_FALSE(isBlockDraftType(SP_TYPE_MTP));
}

TEST(FastTopKSamplerTest, ReturnsInt32MappedTokensWithoutChangingProbabilities) {
    FastTopKSampler sampler(torch::tensor({163839, 163838, 163837, 163836}, torch::kInt64));
    auto            logits = torch::tensor({{1.0f, 2.0f, 5.0f, 3.0f}});
    auto            out    = sampler.forward(logits, 1);

    EXPECT_EQ(out.token_ids.scalar_type(), torch::kInt32);
    EXPECT_EQ(out.token_ids[0][0].item<int32_t>(), 163837);
    EXPECT_TRUE(torch::equal(out.all_probs, torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}})));
}

TEST(SpeculativeSamplerTest, ReusesDoSampleAndUniformBuffersAcrossGreedyStochasticAndMixedBatches) {
    const auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    SpeculativeSampler sampler({}, 2);

    auto run_step = [&](std::initializer_list<bool> do_sample_vals, bool force_all) {
        const int64_t           batch = static_cast<int64_t>(do_sample_vals.size());
        SpeculativeSamplingParams params;
        params.do_sample    = torch::empty({batch}, torch::kBool);
        params.force_accept = torch::full({batch}, force_all, torch::kBool);
        int64_t idx         = 0;
        for (bool v : do_sample_vals) {
            params.do_sample.data_ptr<bool>()[idx++] = v;
            auto gen                                 = torch::make_generator<at::CUDAGeneratorImpl>();
            gen.set_current_seed(42 + idx);
            params.generators.push_back(gen);
        }
        SamplerOutput draft;
        draft.token_ids                = torch::tensor({1, 2}, i32).reshape({1, 2}).repeat({batch, 1});
        draft.token_ids_are_point_mass = true;
        SamplerOutput target;
        target.all_probs = torch::tensor({.1f, .6f, .2f, .1f}, f32).reshape({1, 1, 4}).repeat({batch, 3, 1});
        target.token_ids =
            torch::tensor({1, 3, 2}, i32).reshape({1, 3, 1}).repeat({batch, 1, 1}).reshape({batch * 3, 1});
        return sampler.forward(params, draft, target);
    };

    // 1. All-greedy batch=2: accepts token 0 (1==1), rejects token 1 (3!=2) -> accept_len = 2, tokens = {1, 3, 0}.
    auto greedy_out = run_step({false, false}, false);
    EXPECT_TRUE(torch::equal(greedy_out.accept_len.cpu(), torch::tensor({2, 2}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(greedy_out.accept_tokens.cpu(), torch::tensor({{1, 3, 0}, {1, 3, 0}}, torch::kInt32)));

    // 2. Grow to all-stochastic batch=3, then shrink to mixed batch=2, then all-force batch=2.
    auto stoch_out = run_step({true, true, true}, false);
    EXPECT_EQ(stoch_out.accept_len.sizes(), (torch::IntArrayRef{3}));
    auto mixed_out = run_step({false, true}, false);
    EXPECT_EQ(mixed_out.accept_len[0].item<int32_t>(), 2);
    auto forced_out = run_step({false, false}, true);
    EXPECT_TRUE(torch::equal(forced_out.accept_len.cpu(), torch::tensor({3, 3}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(forced_out.accept_tokens.cpu(), torch::tensor({{1, 2, 2}, {1, 2, 2}}, torch::kInt32)));
}

TEST(SpeculativeSamplerTest, ForwardGreedyDirectMatchesBatchSampleAcrossShapesAndForceAccept) {
    const auto i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(2026);

    for (const int64_t batch : {1, 2, 4, 7, 12}) {
        for (const int64_t gamma : {1, 2, 4, 8, 12}) {
            constexpr int64_t vocab = 64;
            SpeculativeSampler sampler({}, static_cast<size_t>(gamma));
            SpeculativeSampler reference({}, static_cast<size_t>(gamma));

            auto logits = torch::randn({batch * (gamma + 1), vocab}, f32);
            FastTopKSampler fast_argmax(torch::Tensor(), /*materialize_all_probs=*/false);
            auto target_ids = fast_argmax.forward(logits, 1).token_ids;

            auto draft_ids = torch::randint(0, vocab, {batch, gamma}, i32);
            if (batch >= 1) {
                // Guarantee row 0 exercises full acceptance + bonus token path.
                draft_ids[0].copy_(target_ids.reshape({batch, gamma + 1})[0].narrow(0, 0, gamma));
            }
            if (batch >= 2 && gamma >= 2) {
                // Guarantee row 1 accepts a strict prefix and rejects mid-sequence.
                draft_ids[1].copy_(target_ids.reshape({batch, gamma + 1})[1].narrow(0, 0, gamma));
                draft_ids[1][gamma - 1] = (draft_ids[1][gamma - 1] + 1) % vocab;
            }
            if (batch >= 3) {
                // Guarantee row 2 mismatches immediately at column 0.
                draft_ids[2][0] = (target_ids.reshape({batch, gamma + 1})[2][0] + 1) % vocab;
            }

            // Build reference rejection sampling inputs with one-hot point-mass probs.
            SamplerOutput ref_draft;
            ref_draft.token_ids                = draft_ids;
            ref_draft.token_ids_are_point_mass = true;

            SamplerOutput ref_target;
            ref_target.token_ids = target_ids;
            ref_target.all_probs = torch::zeros({batch * (gamma + 1), vocab}, f32);
            ref_target.all_probs.scatter_(1, target_ids.to(torch::kLong), 1.0f);
            ref_target.all_probs = ref_target.all_probs.reshape({batch, gamma + 1, vocab});

            for (int force_mode : {0, 1, 2}) {
                SpeculativeSamplingParams params;
                params.do_sample = torch::zeros({batch}, torch::kBool);
                if (force_mode == 0) {
                    params.force_accept = torch::zeros({batch}, torch::kBool);
                } else if (force_mode == 1) {
                    params.force_accept = torch::ones({batch}, torch::kBool);
                } else {
                    params.force_accept = torch::zeros({batch}, torch::kBool);
                    params.force_accept.data_ptr<bool>()[batch - 1] = true;
                }

                SCOPED_TRACE(testing::Message()
                             << "batch=" << batch << " gamma=" << gamma << " force_mode=" << force_mode);
                const auto actual   = sampler.forwardGreedyDirect(params, draft_ids, target_ids);
                const auto expected = reference.forward(params, ref_draft, ref_target);
                EXPECT_EQ(actual.accept_len.scalar_type(), torch::kInt32);
                EXPECT_EQ(actual.accept_tokens.scalar_type(), torch::kInt32);
                EXPECT_TRUE(torch::equal(actual.accept_len.cpu(), expected.accept_len.cpu()));
                EXPECT_TRUE(torch::equal(actual.accept_tokens.cpu(), expected.accept_tokens.cpu()));
            }
        }
    }

    // Verify padding-safe negative clamping when negative target/draft tokens appear.
    SpeculativeSampler        clamp_sampler({}, 2);
    SpeculativeSamplingParams clamp_params;
    clamp_params.do_sample    = torch::zeros({1}, torch::kBool);
    clamp_params.force_accept = torch::zeros({1}, torch::kBool);
    auto neg_draft            = torch::tensor({{5, 6}}, i32);
    auto neg_target           = torch::tensor({{-1}, {7}, {8}}, i32);
    auto neg_out              = clamp_sampler.forwardGreedyDirect(clamp_params, neg_draft, neg_target);
    EXPECT_TRUE(torch::equal(neg_out.accept_len.cpu(), torch::tensor({1}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(neg_out.accept_tokens.cpu(), torch::tensor({{0, 0, 0}}, torch::kInt32)));

    // Verify matching negative tokens clamp output to 0 while counting as a match,
    // and multi-column target_token_ids reads the trailing column (stride - 1).
    auto neg_match_draft  = torch::tensor({{-1, 6}}, i32);
    auto neg_match_target = torch::tensor({{-1}, {7}, {8}}, i32);
    auto neg_match_out    = clamp_sampler.forwardGreedyDirect(clamp_params, neg_match_draft, neg_match_target);
    EXPECT_TRUE(torch::equal(neg_match_out.accept_len.cpu(), torch::tensor({2}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(neg_match_out.accept_tokens.cpu(), torch::tensor({{0, 7, 0}}, torch::kInt32)));

    auto strided_draft  = torch::tensor({{5, 9}}, i32);
    auto strided_target = torch::tensor({{10, 20, 5}, {11, 21, 9}, {12, 22, 4}}, i32);
    auto strided_out    = clamp_sampler.forwardGreedyDirect(clamp_params, strided_draft, strided_target);
    EXPECT_TRUE(torch::equal(strided_out.accept_len.cpu(), torch::tensor({3}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(strided_out.accept_tokens.cpu(), torch::tensor({{5, 9, 4}}, torch::kInt32)));
}

TEST(SpeculativeSamplerTest, EffectiveProposeStepOverridesConstructedProposeStep) {
    const auto        i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto        f32   = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    constexpr int64_t vocab = 16;
    SpeculativeSampler sampler({}, /*propose_step=*/8);

    // Step 1: Shrink active step to 4 (< constructed 8), mixing greedy, stochastic, and force_accept.
    {
        const int64_t             batch = 3;
        const size_t              k     = 4;
        SpeculativeSamplingParams params;
        params.do_sample    = torch::tensor({false, true, false}, torch::kBool);
        params.force_accept = torch::tensor({false, false, true}, torch::kBool);
        auto gen            = torch::make_generator<at::CUDAGeneratorImpl>();
        gen.set_current_seed(123);
        params.generators = {at::Generator(), gen, at::Generator()};

        SamplerOutput draft;
        draft.token_ids                = torch::tensor({{1, 2, 3, 4}, {2, 3, 4, 5}, {6, 7, 8, 9}}, i32);
        draft.token_ids_are_point_mass = true;

        SamplerOutput target;
        target.token_ids = torch::tensor({1, 2, 10, 4, 5, 2, 3, 4, 5, 11, 0, 0, 0, 0, 12}, i32).reshape({15, 1});
        target.all_probs = torch::zeros({batch, static_cast<int64_t>(k + 1), vocab}, f32);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t pos = 0; pos <= static_cast<int64_t>(k); ++pos) {
                const int64_t tok = target.token_ids[b * (k + 1) + pos][0].item<int64_t>();
                target.all_probs[b][pos][tok] = 1.0f;
            }
        }

        const auto out = sampler.forward(params, draft, target, k);
        EXPECT_EQ(out.accept_tokens.sizes(), (torch::IntArrayRef{3, 5}));
        EXPECT_TRUE(torch::equal(out.accept_len.cpu(), torch::tensor({3, 5, 5}, torch::kInt32)));
        EXPECT_TRUE(torch::equal(
            out.accept_tokens.cpu(),
            torch::tensor({{1, 2, 10, 0, 0}, {2, 3, 4, 5, 11}, {6, 7, 8, 9, 12}}, torch::kInt32)));
    }

    // Step 2: Expand to k=8 then shrink back to k=2 with all-greedy (exercises grow-only dummy uniforms).
    for (const size_t k : {size_t{8}, size_t{2}}) {
        const int64_t             batch = 2;
        SpeculativeSamplingParams params;
        params.do_sample    = torch::zeros({batch}, torch::kBool);
        params.force_accept = torch::tensor({false, true}, torch::kBool);

        auto draft_ids  = torch::arange(1, 1 + static_cast<int64_t>(k), i32).reshape({1, static_cast<int64_t>(k)}).repeat({batch, 1});
        auto target_ids = torch::zeros({batch, static_cast<int64_t>(k + 1), 1}, i32);
        target_ids[0].narrow(0, 0, static_cast<int64_t>(k)).squeeze(1).copy_(draft_ids[0]);
        target_ids[0][static_cast<int64_t>(k)][0] = 15;
        target_ids[1][static_cast<int64_t>(k)][0] = 14;
        auto flat_target                          = target_ids.reshape({batch * static_cast<int64_t>(k + 1), 1});

        const auto greedy_out = sampler.forwardGreedyDirect(params, draft_ids, flat_target, k);
        EXPECT_EQ(greedy_out.accept_tokens.sizes(), (torch::IntArrayRef{batch, static_cast<int64_t>(k + 1)}));
        EXPECT_TRUE(torch::equal(
            greedy_out.accept_len.cpu(),
            torch::tensor({static_cast<int32_t>(k + 1), static_cast<int32_t>(k + 1)}, torch::kInt32)));
        EXPECT_EQ(greedy_out.accept_tokens[0][static_cast<int64_t>(k)].item<int32_t>(), 15);
        EXPECT_EQ(greedy_out.accept_tokens[1][static_cast<int64_t>(k)].item<int32_t>(), 14);

        SamplerOutput ref_draft;
        ref_draft.token_ids                = draft_ids;
        ref_draft.token_ids_are_point_mass = true;
        SamplerOutput ref_target;
        ref_target.token_ids = flat_target;
        ref_target.all_probs = torch::zeros({batch, static_cast<int64_t>(k + 1), vocab}, f32);
        for (int64_t b = 0; b < batch; ++b) {
            for (int64_t pos = 0; pos <= static_cast<int64_t>(k); ++pos) {
                ref_target.all_probs[b][pos][target_ids[b][pos][0].item<int64_t>()] = 1.0f;
            }
        }
        const auto batch_out = sampler.forward(params, ref_draft, ref_target, k);
        EXPECT_TRUE(torch::equal(batch_out.accept_len.cpu(), greedy_out.accept_len.cpu()));
        EXPECT_TRUE(torch::equal(batch_out.accept_tokens.cpu(), greedy_out.accept_tokens.cpu()));
    }
}
}  // namespace
}  // namespace speculative
}  // namespace rtp_llm
