#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/test/ModelTestUtil.h"
#include <ATen/cuda/CUDAGeneratorImpl.h>

using namespace std;
using namespace rtp_llm;

// TODO: make this test device-independent
class SamplerTest: public DeviceTestBase {
public:
    void SetUp() override {
        DeviceTestBase::SetUp();
        SamplerInitParams params{};
        sampler_.reset(new Sampler(params));
    }

protected:
    std::unique_ptr<Sampler> sampler_;
};

namespace {
SamplerInputs makeGreedySamplerInput(int64_t rows) {
    SamplerInputs inputs;
    inputs.batch_size = inputs.batch_size_out = rows;
    inputs.vocab_size                         = 8;
    inputs.step                               = 1;
    inputs.logits                             = torch::zeros({rows, 8}, torch::TensorOptions().device(torch::kCUDA));
    inputs.logits.select(1, 3).fill_(10);
    inputs.token_ids     = torch::zeros({rows, 2}, torch::kInt32);
    inputs.input_lengths = inputs.sequence_lengths = torch::ones({rows}, torch::kInt32);
    inputs.num_beams_in = inputs.num_beams_out = torch::ones({rows}, torch::kInt64);
    inputs.top_k                               = torch::ones({rows}, torch::kInt32);
    inputs.top_p                               = torch::zeros({rows}, torch::kFloat32);
    inputs.temperature                         = torch::ones({rows}, torch::kFloat32);
    inputs.generator.resize(rows);
    return inputs;
}
}  // namespace

TEST_F(SamplerTest, testDynamicBatchCapacityThroughForward) {
    Sampler sampler(SamplerInitParams{1, false});
    for (const int64_t rows : {2, 5, 1, 5}) {
        auto inputs = makeGreedySamplerInput(rows);
        auto output = sampler.forward(inputs);
        EXPECT_TRUE(torch::equal(output.token_ids.select(1, 1).cpu(), torch::full({rows}, 3, torch::kInt32)));
        EXPECT_TRUE(output.success.all().item<bool>());
    }
}

TEST_F(SamplerTest, testFixedBatchCapacityThroughForward) {
    Sampler sampler(SamplerInitParams{1, true});
    auto    oversized = makeGreedySamplerInput(2);
    EXPECT_THROW(sampler.forward(oversized), rtp_llm::RTPException);
    // Rejecting an oversized batch must not prevent a subsequent valid call.
    auto valid = makeGreedySamplerInput(1);
    EXPECT_EQ(sampler.forward(valid).token_ids[0][1].item<int32_t>(), 3);
}

TEST_F(SamplerTest, testCaptureOriginalProbabilitiesKeepsFilteredSampling) {
    SamplerInputs inputs{};
    inputs.logits                 = torch::tensor({{0.1f, 0.2f, 0.3f, 0.4f}}).log().to(torch::kCUDA);
    inputs.token_ids              = torch::tensor({{1, -1}}, torch::kInt32);
    inputs.input_lengths          = torch::tensor({1}, torch::kInt32);
    inputs.sequence_lengths       = torch::tensor({1}, torch::kInt32);
    inputs.vocab_size = 4; inputs.step = 1; inputs.batch_size = 1; inputs.batch_size_out = 1;
    inputs.num_beams_in           = torch::tensor({1L}, torch::kLong);
    inputs.num_beams_out          = torch::tensor({1L}, torch::kLong);
    inputs.top_k                  = torch::tensor({1}, torch::kInt32).pin_memory();
    inputs.top_p                  = torch::tensor({1.0f}).pin_memory();
    inputs.temperature            = torch::tensor({1.0f}).pin_memory();
    inputs.all_probs              = torch::zeros({1, 4}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    inputs.generator.resize(1);
    inputs.capture_original_probs = true;
    auto output = sampler_->forward(inputs);
    ASSERT_TRUE(output.original_all_probs.defined());
    EXPECT_EQ(output.token_ids.cpu()[0][1].item<int32_t>(), 3);
    EXPECT_TRUE(torch::allclose(output.all_probs.cpu(), torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}}), 1e-6, 1e-6));
    EXPECT_TRUE(torch::allclose(output.original_all_probs.cpu(), torch::tensor({{0.1f, 0.2f, 0.3f, 0.4f}}), 1e-6, 1e-6));
}

TEST_F(SamplerTest, testMixedDynamicBeamTransitionsUseIndependentOutput) {
    constexpr size_t batch_size     = 4;
    constexpr size_t batch_size_out = 4;
    constexpr size_t vocab_size     = 16;
    constexpr size_t step           = 2;
    // Sampler inputs always carry token_ids of width step + 1; the greedy kernel
    // writes the newly sampled token into the last column.
    constexpr size_t max_seq_len = step + 1;

    auto logits = torch::full({(int64_t)batch_size, (int64_t)vocab_size}, -100.0f, torch::kFloat32);
    logits[0][5].fill_(10.0f);
    logits[1][6].fill_(10.0f);
    logits[2][7].fill_(10.0f);
    logits[3][8].fill_(10.0f);
    logits = logits.to(torch::kCUDA);

    auto token_ids = torch::tensor({1, 1, -1, 2, 2, -1, 3, 3, -1, 4, 4, -1}, torch::kInt32)
                         .reshape({(int64_t)batch_size, (int64_t)max_seq_len});
    auto input_lengths    = torch::ones({(int64_t)batch_size}, torch::kInt32);
    auto sequence_lengths = torch::full({(int64_t)batch_size}, (int64_t)step, torch::kInt32);
    auto num_beams_in     = torch::tensor({1L, 2L, 2L, 1L}, torch::kLong);
    auto num_beams_out    = torch::tensor({2L, 1L, 1L, 1L}, torch::kLong);
    auto top_k            = torch::ones({(int64_t)batch_size}, torch::kInt32).pin_memory();
    auto top_p            = torch::zeros({(int64_t)batch_size}, torch::kFloat32).pin_memory();
    auto temperature      = torch::ones({(int64_t)batch_size}, torch::kFloat32).pin_memory();
    auto cum_log_probs    = torch::tensor({0.0f, 0.0f, -100.0f, 0.0f}, torch::kFloat32).to(torch::kCUDA);

    std::vector<at::Generator> generators(batch_size);
    SamplerInputs inputs{};
    inputs.logits                      = logits;
    inputs.token_ids                   = token_ids;
    inputs.input_lengths               = input_lengths;
    inputs.sequence_lengths            = sequence_lengths;
    inputs.logits_processor_states_ptr = std::make_shared<LogitsProcessorStates>();
    inputs.vocab_size                  = vocab_size;
    inputs.step                        = step;
    inputs.batch_size                  = batch_size;
    inputs.batch_size_out              = batch_size_out;
    inputs.num_beams_in                = num_beams_in;
    inputs.num_beams_out               = num_beams_out;
    inputs.top_k                       = top_k;
    inputs.top_p                       = top_p;
    inputs.temperature                 = temperature;
    inputs.cum_log_probs               = cum_log_probs;
    inputs.generator                   = generators;

    auto output = sampler_->forward(inputs).token_ids.cpu().contiguous();

    ASSERT_EQ(output.size(0), (int64_t)batch_size_out);
    // The 2->1 group must read its original first parent, not the preceding 1->2 output row.
    EXPECT_EQ(output[2][0].item<int32_t>(), 2);
    EXPECT_EQ(output[2][1].item<int32_t>(), 2);
    // A 1->1 subgroup still needs its history copied when another group requires separate output storage.
    EXPECT_EQ(output[3][0].item<int32_t>(), 4);
    EXPECT_EQ(output[3][1].item<int32_t>(), 4);
    EXPECT_EQ(output[3][step].item<int32_t>(), 8);
}

TEST_F(SamplerTest, testGeneralSampling) {
    size_t batch_size = 5;
    size_t vocab_size = 8;

    // logits must be on CUDA (GPU kernel operates on them directly)
    auto logits = torch::tensor(
                      {
                          0.1f, 0.1f, 0.2f,  0.1f,  0.3f,  0.1f,  0.1f,  0.1f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f, 6.0f,
                          7.0f, 8.0f, 0.01f, 0.02f, 0.04f, 0.08f, 0.16f, 0.32f, 0.64f, 0.01f, 0.1f,  0.2f,  0.3f, 0.4f,
                          0.5f, 0.6f, 0.7f,  0.8f,  0.99f, 0.98f, 0.97f, 0.96f, 0.95f, 0.94f, 0.93f, 0.92f,
                      },
                      torch::kFloat32)
                      .reshape({(int64_t)batch_size, (int64_t)vocab_size})
                      .to(torch::kCUDA);

    int32_t step = 3;  // also max_input_length - 1

    // token_ids cloned to GPU inside sampleGreedy — regular CPU memory is fine
    auto output_token_ids = torch::tensor({1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 2, 0, 3, 3, 0, 0, 8, 2, 3, 0}, torch::kInt32)
                                .reshape({(int64_t)batch_size, step + 1});

    auto input_lengths    = torch::tensor({1, 1, 1, 1, 1}, torch::kInt32);
    auto sequence_lengths = torch::tensor({1, 2, 3, 2, 3}, torch::kInt32);

    // num_beams accessed from host code only — regular CPU
    auto num_beams_in  = torch::tensor({1L, 1L, 1L, 1L, 1L}, torch::kLong);
    auto num_beams_out = torch::tensor({1L, 1L, 1L, 1L, 1L}, torch::kLong);

    // cum_log_probs on CUDA (kernel writes to it)
    auto cum_log_probs = torch::tensor({-1.0f, -1.0f, -1.0f, -1.0f, -1.0f}, torch::kFloat32).to(torch::kCUDA);

    // These are read from CPU (std::any_of) AND from GPU (flashinfer kernels).
    // Must use pin_memory() for dual CPU+GPU access (like original cudaMallocHost).
    auto repetition_penalty = torch::tensor({1.0f, 1.0f, 1.0f, 10000.0f, 1.0f}, torch::kFloat32).pin_memory();
    auto presence_penalty   = torch::tensor({0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32).pin_memory();
    auto frequency_penalty  = torch::tensor({0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32).pin_memory();

    auto top_k       = torch::tensor({1, 4, 0, 0, 8}, torch::kInt32).pin_memory();
    auto top_p       = torch::tensor({0.0f, 0.0f, 0.001f, 0.99f, 0.9f}, torch::kFloat32).pin_memory();
    auto temperature = torch::tensor({0.1f, 0.001f, 0.2f, 1.0f, 100.0f}, torch::kFloat32).pin_memory();

    LogitsProcessorStatesPtr state_ptr = std::make_shared<LogitsProcessorStates>();

    std::vector<at::Generator> generator;
    generator.resize(batch_size);

    SamplerInputs inputs{};
    inputs.logits                      = logits.clone();
    inputs.token_ids                   = output_token_ids.clone();
    inputs.input_lengths               = input_lengths;
    inputs.sequence_lengths            = sequence_lengths;
    inputs.logits_processor_states_ptr = state_ptr;
    inputs.vocab_size                  = size_t(vocab_size);
    inputs.step                        = size_t(step);
    inputs.batch_size                  = batch_size;
    inputs.batch_size_out              = batch_size;
    inputs.num_beams_in                = num_beams_in;
    inputs.num_beams_out               = num_beams_out;
    inputs.top_k                       = top_k;
    inputs.top_p                       = top_p;
    inputs.temperature                 = temperature;
    inputs.repetition_penalty          = repetition_penalty;
    inputs.presence_penalty            = presence_penalty;
    inputs.frequency_penalty           = frequency_penalty;
    inputs.cum_log_probs               = cum_log_probs.clone();
    inputs.generator                   = generator;

    auto outputs = sampler_->forward(inputs);
    std::cout << "output_token_ids: " << outputs.token_ids.cpu() << std::endl;
    std::cout << "cum_log_probs: " << outputs.cum_log_probs.cpu() << std::endl;

    auto token_ids_cpu         = outputs.token_ids.cpu().contiguous();
    auto output_token_ids_host = std::vector<int32_t>(token_ids_cpu.data_ptr<int32_t>(),
                                                      token_ids_cpu.data_ptr<int32_t>() + token_ids_cpu.numel());
    auto cum_log_probs_cpu     = outputs.cum_log_probs.cpu().contiguous();
    auto cum_log_probs_host    = std::vector<float>(cum_log_probs_cpu.data_ptr<float>(),
                                                 cum_log_probs_cpu.data_ptr<float>() + cum_log_probs_cpu.numel());

    ASSERT_EQ(output_token_ids_host[3], 4);
    ASSERT_EQ(output_token_ids_host[7], 7);
    ASSERT_EQ(output_token_ids_host[11], 6);

    vector<vector<int32_t>> token_bins(batch_size, vector<int32_t>(vocab_size, 0));
    for (size_t i = 0; i < 10000; i++) {

        inputs.token_ids     = output_token_ids.clone();
        inputs.cum_log_probs = cum_log_probs.clone();
        outputs              = sampler_->forward(inputs);

        token_ids_cpu         = outputs.token_ids.cpu().contiguous();
        output_token_ids_host = std::vector<int32_t>(token_ids_cpu.data_ptr<int32_t>(),
                                                     token_ids_cpu.data_ptr<int32_t>() + token_ids_cpu.numel());
        for (size_t j = 0; j < batch_size; j++) {
            token_bins[j][output_token_ids_host[j * (step + 1) + step]]++;
        }
    }

    for (size_t j = 0; j < batch_size; j++) {
        printf("batch %ld: ", j);
        for (size_t i = 0; i < vocab_size; i++) {
            printf("%d ", token_bins[j][i]);
        }
        printf("\n");
    }

    for (size_t i = 0; i < batch_size; i++) {
        // batch 0: top_k = 1 and top_p = 0, expected deterministic output
        if (i == 0) {
            for (size_t token = 0; token < vocab_size; token++) {
                if (token == 4) {
                    ASSERT_EQ(token_bins[i][token], 10000);
                } else {
                    ASSERT_EQ(token_bins[i][token], 0);
                }
            }
        }

        // batch 1: top_k > 1 but temperature = 0.001, expected deterministic output
        if (i == 1) {
            for (size_t token = 0; token < vocab_size; token++) {
                if (token == 7) {
                    ASSERT_EQ(token_bins[i][token], 10000);
                } else {
                    ASSERT_EQ(token_bins[i][token], 0);
                }
            }
        }
        // batch 2: top_k = 0 and top_p = 0.001, expected deterministic output
        if (i == 2) {
            for (size_t token = 0; token < vocab_size; token++) {
                if (token == 6) {
                    ASSERT_EQ(token_bins[i][token], 10000);
                } else {
                    ASSERT_EQ(token_bins[i][token], 0);
                }
            }
        }
        // batch 3: top_p = 0.99 thus expected evenly distributed output
        // except token 3, which should be punished by repetition_penalty
        if (i == 3) {
            ASSERT_EQ(std::min_element(token_bins[3].begin(), token_bins[3].end()), token_bins[3].begin() + 3);
            for (size_t token = 0; token < vocab_size; token++) {
                ASSERT_GT(token_bins[i][token], 0);
            }
        }
    }

    auto oracle_logits        = logits[1].repeat({(int64_t)batch_size, 1});
    inputs.repetition_penalty = inputs.presence_penalty = inputs.frequency_penalty = torch::Tensor();
    inputs.temperature = torch::ones({(int64_t)batch_size}, torch::kFloat32).pin_memory();
    inputs.top_k.fill_(1);
    inputs.top_p.fill_(1.0f);
    inputs.logits        = oracle_logits.clone();
    inputs.all_probs     = torch::empty_like(oracle_logits);
    inputs.cum_log_probs = torch::Tensor();
    outputs              = sampler_->forward(inputs);
    auto point_mass      = torch::zeros_like(oracle_logits).scatter_(1, oracle_logits.argmax(-1, true), 1.0);
    EXPECT_TRUE(torch::allclose(outputs.all_probs, point_mass));

    // The original top token probability exceeds 0.5, so top-p keeps only token 7.
    inputs.top_k.fill_(2);
    inputs.top_p.fill_(0.5f);
    inputs.token_ids     = output_token_ids.clone();
    inputs.logits        = oracle_logits.clone();
    inputs.all_probs     = torch::empty({(int64_t)batch_size, 4}, logits.options());
    inputs.cum_log_probs = cum_log_probs.clone();
    outputs              = sampler_->forward(inputs);
    EXPECT_TRUE(
        torch::equal(outputs.token_ids.select(1, step).cpu(), torch::full({(int64_t)batch_size}, 7, torch::kInt32)));
    EXPECT_EQ(outputs.all_probs.sizes().vec(), point_mass.sizes().vec());
    EXPECT_TRUE(torch::equal(outputs.all_probs, point_mass));
    EXPECT_TRUE(torch::allclose(outputs.cum_log_probs, cum_log_probs));
}

TEST_F(SamplerTest, JointTopKTopPReturnedProbabilitySupport) {
    auto makeInputs = [](bool return_probs) {
        SamplerInputs input;
        input.logits =
            torch::tensor({0.30f, 0.28f, 0.22f, 0.20f}, torch::kFloat32).log().repeat({32, 1}).to(torch::kCUDA);
        input.token_ids                   = torch::zeros({32, 2}, torch::kInt32);
        input.input_lengths               = torch::ones({32}, torch::kInt32);
        input.sequence_lengths            = torch::ones({32}, torch::kInt32);
        input.logits_processor_states_ptr = std::make_shared<LogitsProcessorStates>();
        input.vocab_size                  = 4;
        input.step                        = 1;
        input.batch_size = input.batch_size_out = 32;
        input.num_beams_in = input.num_beams_out = torch::ones({32}, torch::kLong);
        input.top_k                              = torch::full({32}, 3, torch::kInt32).pin_memory();
        input.top_p                              = torch::full({32}, 0.7f, torch::kFloat32).pin_memory();
        input.temperature                        = torch::ones({32}, torch::kFloat32).pin_memory();
        input.do_sample                          = torch::ones({32}, torch::kBool).pin_memory();
        if (return_probs) {
            input.all_probs     = torch::zeros_like(input.logits);
            input.cum_log_probs = torch::zeros({32}, input.logits.options());
        }
        for (uint64_t seed = 0; seed < 32; ++seed) {
            input.generator.push_back(torch::make_generator<at::CUDAGeneratorImpl>());
            input.generator.back().set_current_seed(seed);
        }
        return input;
    };
    auto sampling_only   = makeInputs(false);
    auto original_tokens = sampler_->forward(sampling_only).token_ids.cpu().clone();
    auto input           = makeInputs(true);
    auto result          = sampler_->forward(input);
    auto tokens          = result.token_ids.cpu();
    EXPECT_TRUE(torch::equal(original_tokens, tokens));
    for (size_t row = 0; row < input.generator.size(); ++row) {
        EXPECT_TRUE(torch::equal(sampling_only.generator[row].get_state(), input.generator[row].get_state()));
    }
    // Original-probability nucleus is {0, 1, 2}; intersecting top-k keeps all three.
    auto expected = torch::tensor({0.375f, 0.35f, 0.275f, 0.0f}, torch::kFloat32).repeat({32, 1});
    EXPECT_TRUE(torch::allclose(result.all_probs.cpu(), expected, 1e-5, 1e-7));
    auto selected = tokens.select(1, 1).to(torch::kLong).reshape({32, 1});
    EXPECT_TRUE((selected == 2).any().item<bool>());
    EXPECT_TRUE(
        torch::allclose(result.cum_log_probs.cpu(), expected.gather(1, selected).log().reshape({32}), 1e-5, 1e-6));
}
