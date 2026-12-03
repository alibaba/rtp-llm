#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "torch/all.h"

#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/MultiSeqLogitsProcessor.h"
#include "rtp_llm/cpp/utils/DeviceTensorUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {

class DummyVocabMaskProcessor: public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }
};

class MultiSeqLogitsProcessorTest: public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        rtp_llm::initLogger();
    }
};

TEST_F(MultiSeqLogitsProcessorTest, MasksFinishedSequencesWithImmediateHostReuse) {
    constexpr int64_t batch_size = 4;
    constexpr int64_t vocab_size = 131072;

    for (int iter = 0; iter < 8; ++iter) {
        const int64_t eos_token_id = 1024 + iter * 257;
        auto          query        = std::make_shared<GenerateInput>();
        query->input_ids           = torch::tensor({1}, torch::kInt32);
        query->generate_config     = std::make_shared<GenerateConfig>();
        query->generate_config->num_return_sequences = 2;
        auto processor = MultiSeqLogitsProcessor::fromGenerateInput(query, eos_token_id);
        ASSERT_NE(processor, nullptr);

        SamplerInputs inputs;
        inputs.logits        = torch::zeros({batch_size, vocab_size}, preferredDeviceOptions(torch::kFloat32));
        inputs.finished_mask = torch::tensor({false, true, true, false}, torch::kBool);
        ASSERT_FALSE(processor->process(inputs, 0, batch_size).has_value());

        auto processed_logits = inputs.logits.cpu().contiguous();
        auto probabilities    = processed_logits.softmax(-1);
        for (int64_t row : {0L, 3L}) {
            EXPECT_FLOAT_EQ(processed_logits[row].abs().max().item<float>(), 0.0f);
        }
        for (int64_t row : {1L, 2L}) {
            EXPECT_FLOAT_EQ(processed_logits[row][eos_token_id].item<float>(), 0.0f);
            EXPECT_FLOAT_EQ(probabilities[row][eos_token_id].item<float>(), 1.0f);
            EXPECT_FLOAT_EQ(probabilities[row][0].item<float>(), 0.0f);
            EXPECT_FLOAT_EQ(probabilities[row][vocab_size - 1].item<float>(), 0.0f);
        }
    }
}

TEST_F(MultiSeqLogitsProcessorTest, GenerateVocabMaskImmediateReturnSafety) {
    constexpr size_t batch_size = 3;
    constexpr size_t vocab_size = 131072;
    DummyVocabMaskProcessor processor;

    for (size_t iter = 0; iter < 8; ++iter) {
        const size_t t0 = 17 + iter * 89;
        const size_t t1 = 65536 + iter * 113;
        const size_t t2 = vocab_size - 1 - iter * 23;

        std::vector<std::vector<size_t>> batch_candidate_token_ids = {{t0}, {t0, t1}, {t2}};
        auto logits = torch::zeros({static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)},
                                   preferredDeviceOptions(torch::kFloat32));
        auto mask   = processor.generateVocabMask(batch_size, vocab_size, batch_candidate_token_ids);
        processor.maskLogits(logits, mask);

        auto logits_cpu = logits.cpu().contiguous();
        auto probs      = logits_cpu.softmax(-1);
        EXPECT_FLOAT_EQ(logits_cpu[0][t0].item<float>(), 0.0f);
        EXPECT_FLOAT_EQ(probs[0][t0].item<float>(), 1.0f);
        EXPECT_FLOAT_EQ(logits_cpu[1][t0].item<float>(), 0.0f);
        EXPECT_FLOAT_EQ(logits_cpu[1][t1].item<float>(), 0.0f);
        EXPECT_NEAR(probs[1][t0].item<float>(), 0.5f, 1e-5f);
        EXPECT_NEAR(probs[1][t1].item<float>(), 0.5f, 1e-5f);
        EXPECT_FLOAT_EQ(logits_cpu[2][t2].item<float>(), 0.0f);
        EXPECT_FLOAT_EQ(probs[2][t2].item<float>(), 1.0f);
    }
}

}  // namespace
}  // namespace rtp_llm
