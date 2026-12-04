#include <stdexcept>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpDSparkCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpDSparkSampling.h"

namespace rtp_llm {
namespace {

TEST(DSparkContractsTest, ZeroConfidenceUsesStableRequestOrderAtFractionalBudget) {
    const auto rates      = torch::zeros({3, 8}, torch::kFloat32);
    const auto identities = torch::tensor({2, 0, 1}, torch::kInt64);
    // ceil(3 * 3.4) = 11 draft rows. Ties follow request identity, not
    // current scheduler position, and each selected request stays a prefix.
    const auto lengths = speculative::DSparkSampler::buildValidDraftLengths(rates, identities, 11);
    EXPECT_TRUE(torch::equal(lengths, torch::tensor({3, 0, 8}, torch::kInt32)));
    EXPECT_EQ(lengths.sum().item<int64_t>(), 11);
}

TEST(DSparkContractsTest, PrefixBudgetZeroAndFullRetainOneAnchorPerRequest) {
    const auto rates      = torch::ones({2, 8}, torch::kFloat32);
    const auto identities = torch::tensor({1, 0}, torch::kInt64);
    auto       lengths    = speculative::DSparkSampler::buildValidDraftLengths(rates, identities, 0);
    EXPECT_TRUE(torch::equal(lengths + 1, torch::ones({2}, torch::kInt32)));
    lengths = speculative::DSparkSampler::buildValidDraftLengths(rates, identities, 16);
    EXPECT_TRUE(torch::equal(lengths + 1, torch::full({2}, 9, torch::kInt32)));
}

TEST(DSparkContractsTest, FailedTargetPublicationStillDrainsDraftBeforeReduction) {
    struct Writer: ModelBase {
        GptModelOutputs forward(const GptModelInputs&) override {
            return {};
        }
        std::string waitCacheStorePublication() override {
            ++waits;
            if (fail)
                throw std::runtime_error("test callback failure");
            return {};
        }
        int  waits = 0;
        bool fail  = false;
    };
    Writer target;
    Writer draft;
    target.fail = true;
    ParallelismConfig parallel;
    parallel.tp_size = 2;
    torch::Tensor status;
    int           reductions = 0;
    // The injected reducer never accesses CUDA, so this ordering test needs
    // no GPU or cache-store service.
    const torch::Stream stream(torch::Stream::DEFAULT, torch::Device(torch::kCPU));
    const auto error = mtp::finishDSparkCachePublication(&target, &draft, parallel, stream, status, [&](bool local_ok) {
        EXPECT_EQ(target.waits, 1);
        EXPECT_EQ(draft.waits, 1);
        EXPECT_FALSE(local_ok);
        ++reductions;
        return false;
    });
    EXPECT_EQ(reductions, 1);
    EXPECT_NE(error.find("test callback failure"), std::string::npos);
}

}  // namespace
}  // namespace rtp_llm
