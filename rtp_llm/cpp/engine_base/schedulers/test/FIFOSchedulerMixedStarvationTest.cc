#include <memory>
#include <vector>

#include "autil/TimeUtility.h"
#include "gtest/gtest.h"
#include "torch/all.h"

#define private public
#define protected public
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#undef protected
#undef private
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace {

class FIFOSchedulerMixedStarvationTest: public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        rtp_llm::initLogger();
    }

    static GenerateStreamPtr makeTestStream(const std::vector<int>& ids,
                                            const ModelConfig&      model_config,
                                            const RuntimeConfig&    runtime_config,
                                            const ResourceContext&  resource_context,
                                            int                     max_new_tokens) {
        auto query                             = std::make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor(ids, torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        return std::make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    }

    static void expireStream(const GenerateStreamPtr& stream) {
        stream->generateConfig()->timeout_ms = 1;
        stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 100 * 1000);
    }

    void SetUp() override {
        auto cache_config = test::makeSimpleMhaCacheConfig(1, 64, 1, DataType::TYPE_FP16, 1, 4);
        cache_manager_    = std::make_shared<KVCacheManager>(cache_config);
        ASSERT_TRUE(cache_manager_->init());

        resource_context_.cache_manager = cache_manager_;
        resource_context_.role_type     = RoleType::PDFUSION;

        model_config_.max_seq_len                  = 8192;
        model_config_.attn_config.tokens_per_block = 1;

        runtime_config_.max_generate_batch_size                       = 16;
        runtime_config_.fifo_scheduler_config.max_batch_tokens_size   = 8192;
        runtime_config_.fifo_scheduler_config.pdfusion_scheduler_mode = "mixed";
        runtime_config_.fifo_scheduler_config.prefill_chunk_size      = 0;

        pd_sep_config_.role_type = RoleType::PDFUSION;
        scheduler_               = std::make_unique<FIFOScheduler>(runtime_config_,
                                                   model_config_,
                                                   pd_sep_config_,
                                                   parallelism_config_,
                                                   cache_manager_,
                                                   nullptr,
                                                   1,
                                                   true);
        ASSERT_TRUE(scheduler_->allow_mixed_prefill_decode_);
    }

    GenerateStreamPtr makeStream(const std::vector<int>& ids, int max_new_tokens) const {
        return makeTestStream(ids, model_config_, runtime_config_, resource_context_, max_new_tokens);
    }

    std::shared_ptr<KVCacheManager> cache_manager_;
    ResourceContext                 resource_context_;
    ModelConfig                     model_config_;
    RuntimeConfig                   runtime_config_;
    PDSepConfig                     pd_sep_config_;
    ParallelismConfig               parallelism_config_;
    std::unique_ptr<FIFOScheduler>  scheduler_;
};

TEST_F(FIFOSchedulerMixedStarvationTest, testMixedAdmissionYieldsToWaitingPrefillOnlyStream) {
    auto g1 = makeStream({1, 2}, /*max_new_tokens=*/4);
    ASSERT_TRUE(scheduler_->enqueue(g1).ok());
    auto first = scheduler_->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first->streams.size(), 1u);
    EXPECT_EQ(first->streams.front().get(), g1.get());

    auto p1 = makeStream({3, 4}, /*max_new_tokens=*/0);
    ASSERT_TRUE(scheduler_->enqueue(p1).ok());

    std::vector<GenerateStreamPtr> active_gen{g1};
    for (size_t round = 0; round + 1 < FIFOScheduler::kMaxMixedModeSkipRounds; ++round) {
        auto g_next = makeStream({5 + static_cast<int>(round)}, 4);
        ASSERT_TRUE(scheduler_->enqueue(g_next).ok());
        auto res = scheduler_->schedule();
        ASSERT_TRUE(res.ok());
        active_gen.push_back(g_next);
        EXPECT_EQ(res->streams.size(), active_gen.size());
        EXPECT_EQ(p1->getStatus(), StreamState::WAITING);
        EXPECT_FALSE(scheduler_->draining_for_opposite_mode_);
    }

    auto g_blocked = makeStream({20}, /*max_new_tokens=*/4);
    ASSERT_TRUE(scheduler_->enqueue(g_blocked).ok());
    auto trigger_res = scheduler_->schedule();
    ASSERT_TRUE(trigger_res.ok());
    EXPECT_EQ(trigger_res->streams.size(), active_gen.size());
    EXPECT_TRUE(scheduler_->draining_for_opposite_mode_);
    EXPECT_EQ(p1->getStatus(), StreamState::WAITING);
    EXPECT_EQ(g_blocked->getStatus(), StreamState::WAITING);

    auto g_blocked_2 = makeStream({21}, /*max_new_tokens=*/4);
    ASSERT_TRUE(scheduler_->enqueue(g_blocked_2).ok());
    auto hold_res = scheduler_->schedule();
    ASSERT_TRUE(hold_res.ok());
    EXPECT_EQ(hold_res->streams.size(), active_gen.size());
    EXPECT_EQ(g_blocked->getStatus(), StreamState::WAITING);
    EXPECT_EQ(g_blocked_2->getStatus(), StreamState::WAITING);
    EXPECT_EQ(p1->getStatus(), StreamState::WAITING);

    for (const auto& g : active_gen) {
        g->reportEvent(StreamEvents::GenerateDone);
    }
    auto p1_res = scheduler_->schedule();
    ASSERT_TRUE(p1_res.ok());
    ASSERT_EQ(p1_res->streams.size(), 1u);
    EXPECT_EQ(p1_res->streams.front().get(), p1.get());
    EXPECT_EQ(p1->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(scheduler_->draining_for_opposite_mode_);
    EXPECT_EQ(scheduler_->mixed_mode_skip_rounds_, 0u);

    p1->reportEvent(StreamEvents::GenerateDone);
    auto gen_resumed = scheduler_->schedule();
    ASSERT_TRUE(gen_resumed.ok());
    EXPECT_EQ(gen_resumed->streams.size(), 2u);
    EXPECT_EQ(g_blocked->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(g_blocked_2->getStatus(), StreamState::RUNNING);
}

TEST_F(FIFOSchedulerMixedStarvationTest, testMixedAdmissionReapsTimedOutSkippedPrefillOnlyStream) {
    auto g1 = makeStream({1, 2}, /*max_new_tokens=*/4);
    ASSERT_TRUE(scheduler_->enqueue(g1).ok());
    auto first = scheduler_->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first->streams.size(), 1u);

    auto p1 = makeStream({3, 4}, /*max_new_tokens=*/0);
    expireStream(p1);
    auto g2 = makeStream({5, 6}, /*max_new_tokens=*/4);
    ASSERT_TRUE(scheduler_->enqueue(p1).ok());
    ASSERT_TRUE(scheduler_->enqueue(g2).ok());

    auto res = scheduler_->schedule();
    ASSERT_TRUE(res.ok());
    EXPECT_EQ(res->streams.size(), 2u);
    EXPECT_EQ(p1->getStatus(), StreamState::FINISHED);
    EXPECT_TRUE(p1->hasError());
    EXPECT_EQ(p1->statusInfo().code(), ErrorCode::GENERATE_TIMEOUT);
    EXPECT_EQ(g2->getStatus(), StreamState::RUNNING);
    EXPECT_EQ(scheduler_->waitingStreamsSize(), 0);
    EXPECT_FALSE(scheduler_->draining_for_opposite_mode_);
    EXPECT_EQ(scheduler_->mixed_mode_skip_rounds_, 0u);
}

}  // namespace
}  // namespace rtp_llm
