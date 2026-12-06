#include <gtest/gtest.h>
#include <atomic>
#include <chrono>
#include <cstring>
#include <future>
#include "rtp_llm/cpp/cache/connector/p2p/PrefillResultStore.h"
#include "rtp_llm/cpp/utils/TimeUtil.h"

namespace rtp_llm {

class PrefillResultStoreTest: public ::testing::Test {
protected:
    void SetUp() override {
        deadline_ = currentTimeMs() + 5000;
        store_.updateDeadline("request", deadline_);
    }

    PrefillResultStore::SideChannelData data(int64_t token = 42) {
        PrefillResultStore::SideChannelData result;
        result.has_first_token = true;
        result.first_token_id  = token;
        return result;
    }

    PrefillResultStore store_;
    int64_t            deadline_;
};

TEST_F(PrefillResultStoreTest, CancellationCallbackCanPublishWithoutStoreLock) {
    bool called = false;
    EXPECT_TRUE(store_.waitPrefillPayloadReady("request", deadline_, [&] {
        called = true;
        std::unique_lock<std::mutex> probe(store_.mutex_, std::try_to_lock);
        EXPECT_TRUE(probe.owns_lock());
        if (!probe.owns_lock()) {
            return true;
        }
        probe.unlock();
        store_.publishPrefillPayload("request", data());
        return false;
    }));
    EXPECT_TRUE(called);
    EXPECT_TRUE(store_.takePrefillPayload("request").has_value());
}

TEST_F(PrefillResultStoreTest, PublishBeforeWaitAndConsumeOnce) {
    store_.publishPrefillPayload("request", data(0));
    ASSERT_TRUE(store_.waitPrefillPayloadReady("request", deadline_));
    auto result = store_.takePrefillPayload("request");
    ASSERT_TRUE(result.has_value());
    EXPECT_TRUE(result->has_first_token);
    EXPECT_EQ(result->first_token_id, 0);
    EXPECT_FALSE(store_.takePrefillPayload("request").has_value());
    store_.publishPrefillPayload("request", data(99));
    EXPECT_FALSE(store_.waitPrefillPayloadReady("request", deadline_));
}

TEST_F(PrefillResultStoreTest, WaitBeforePublish) {
    std::promise<void> entered;
    std::atomic<bool>  signalled{false};
    auto               waiter = std::async(std::launch::async, [&] {
        return store_.waitPrefillPayloadReady("request", deadline_, [&] {
            if (!signalled.exchange(true)) {
                entered.set_value();
            }
            return false;
        });
    });
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(1)), std::future_status::ready);
    store_.publishPrefillPayload("request", data());
    ASSERT_EQ(waiter.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_TRUE(waiter.get());
}

TEST_F(PrefillResultStoreTest, ErasedRequestRejectsLateResult) {
    store_.eraseRequest("request");
    store_.publishPrefillPayload("request", data());
    EXPECT_FALSE(store_.waitPrefillPayloadReady("request", deadline_));
    EXPECT_FALSE(store_.takePrefillPayload("request").has_value());
}

TEST_F(PrefillResultStoreTest, TerminalDropsPayloadOutsideStoreLock) {
    auto result          = data();
    bool destroyed       = false;
    result.propose_probs = torch::from_blob(
        new float[1]{1.0f},
        {1},
        [&](void* ptr) {
            // Tensor destruction must not run under the result lock.
            store_.updateDeadline("other", deadline_);
            destroyed = true;
            delete[] static_cast<float*>(ptr);
        },
        torch::TensorOptions().dtype(torch::kFloat32));
    store_.publishPrefillPayload("request", std::move(result));
    auto retired = store_.eraseRequest("request");
    EXPECT_FALSE(destroyed);
    retired.reset();
    EXPECT_TRUE(destroyed);
    EXPECT_FALSE(store_.takePrefillPayload("request").has_value());
}

TEST_F(PrefillResultStoreTest, TerminalWakesWaiter) {
    std::promise<void> entered;
    std::atomic<bool>  signalled{false};
    auto               waiter = std::async(std::launch::async, [&] {
        return store_.waitPrefillPayloadReady("request", deadline_, [&] {
            if (!signalled.exchange(true)) {
                entered.set_value();
            }
            return false;
        });
    });
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(1)), std::future_status::ready);
    store_.eraseRequest("request");
    ASSERT_EQ(waiter.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_FALSE(waiter.get());
}

TEST_F(PrefillResultStoreTest, CancelledWaitDoesNotConsumePayload) {
    store_.publishPrefillPayload("request", data());
    EXPECT_FALSE(store_.waitPrefillPayloadReady("request", deadline_, [] { return true; }));
    EXPECT_TRUE(store_.takePrefillPayload("request").has_value());
}

TEST_F(PrefillResultStoreTest, WaitUsesEarlierCallerOrRequestDeadline) {
    store_.publishPrefillPayload("request", data());
    EXPECT_FALSE(store_.waitPrefillPayloadReady("request", currentTimeMs() - 1));
    store_.updateDeadline("request", currentTimeMs() - 1);
    EXPECT_FALSE(store_.waitPrefillPayloadReady("request", deadline_));
}

TEST_F(PrefillResultStoreTest, ExpiredResultCannotBePublishedOrConsumedBeforeCleanup) {
    store_.publishPrefillPayload("request", data());
    store_.updateDeadline("request", currentTimeMs() - 1);
    EXPECT_FALSE(store_.takePrefillPayload("request").has_value());
    auto retired = store_.clearPrefillPayload("request");
    ASSERT_TRUE(retired.has_value());
    store_.publishPrefillPayload("request", data(99));
    EXPECT_FALSE(store_.clearPrefillPayload("request").has_value());
}

TEST_F(PrefillResultStoreTest, DeadlineUpdateWakesPendingWaiter) {
    std::promise<void> entered;
    std::atomic<bool>  signalled{false};
    auto               waiter = std::async(std::launch::async, [&] {
        return store_.waitPrefillPayloadReady("request", deadline_, [&] {
            if (!signalled.exchange(true)) {
                entered.set_value();
            }
            return false;
        });
    });
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(1)), std::future_status::ready);
    store_.updateDeadline("request", currentTimeMs() - 1);
    ASSERT_EQ(waiter.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_FALSE(waiter.get());
}

TEST_F(PrefillResultStoreTest, ClearDoesNotEndRequest) {
    store_.publishPrefillPayload("request", data());
    EXPECT_TRUE(store_.clearPrefillPayload("request").has_value());
    EXPECT_FALSE(store_.takePrefillPayload("request").has_value());
    store_.publishPrefillPayload("request", data(99));
    auto result = store_.takePrefillPayload("request");
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(result->first_token_id, 99);
}

TEST_F(PrefillResultStoreTest, StopWakesWaiter) {
    std::promise<void> entered;
    std::atomic<bool>  signalled{false};
    auto               waiter = std::async(std::launch::async, [&] {
        return store_.waitPrefillPayloadReady("request", deadline_, [&] {
            if (!signalled.exchange(true)) {
                entered.set_value();
            }
            return false;
        });
    });
    ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(1)), std::future_status::ready);
    store_.stop();
    ASSERT_EQ(waiter.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_FALSE(waiter.get());
}

TEST_F(PrefillResultStoreTest, FillsTokenReuseMtpAndFirstTokenTensors) {
    auto result             = data(0);
    result.total_reuse_len  = 12;
    result.writeback_first_use_len = 4;
    result.local_reuse_len  = 8;
    result.remote_reuse_len = 4;
    result.memory_reuse_len = 3;
    result.disk_reuse_len   = 1;
    result.propose_tokens   = {7, 8};
    result.propose_probs    = torch::ones({2}, torch::kFloat32);
    result.propose_hidden   = torch::ones({2, 4}, torch::kFloat16);
    result.position_ids     = {10, 11};
    result.first_token_tensors.emplace("first_token_logits", torch::ones({1, 4}, torch::kFloat32));
    P2PConnectorStartLoadResponsePB response;
    (*response.mutable_payload()->mutable_tensors())["old"].mutable_tensor();
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
    const auto& payload = response.payload();
    EXPECT_TRUE(payload.has_first_generate_token());
    EXPECT_EQ(payload.first_generate_token_id(), 0);
    EXPECT_EQ(payload.total_reuse_len(), 12);
    EXPECT_EQ(payload.writeback_first_use_len(), 4);
    EXPECT_EQ(payload.local_reuse_len(), 8);
    EXPECT_EQ(payload.remote_reuse_len(), 4);
    EXPECT_EQ(payload.memory_reuse_len(), 3);
    EXPECT_EQ(payload.disk_reuse_len(), 1);
    EXPECT_EQ(payload.tensors().count("old"), 0);
    EXPECT_EQ(payload.tensors().at("propose_tokens").tensor().int32_data().size(), 2 * sizeof(int32_t));
    EXPECT_EQ(payload.tensors().at("propose_probs").tensor().fp32_data().size(), 2 * sizeof(float));
    EXPECT_EQ(payload.tensors().at("propose_hidden").tensor().fp16_data().size(), 16u);
    EXPECT_EQ(payload.tensors().at("position_ids").tensor().int32_data().size(), 2 * sizeof(int32_t));
    EXPECT_EQ(payload.tensors().at("first_token_logits").tensor().shape_size(), 2);
}

TEST_F(PrefillResultStoreTest, RngOffsetPreservesPresenceAndFullWidth) {
    P2PConnectorStartLoadResponsePB response;
    auto                            result = data();
    for (uint64_t offset : {uint64_t{0}, uint64_t{1} << 63}) {
        result.has_rng_state = true;
        result.rng_offset    = offset;
        ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
        P2PConnectorStartLoadResponsePB received;
        ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
        EXPECT_TRUE(received.payload().has_rng_state());
        EXPECT_EQ(received.payload().rng_offset(), offset);
    }
    result.has_rng_state = false;
    result.rng_offset    = 0;
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
    EXPECT_FALSE(response.payload().has_rng_state());
}

TEST_F(PrefillResultStoreTest, OmitsAbsentAndZeroElementSpeculativeTensors) {
    P2PConnectorStartLoadResponsePB response;
    auto                            result = data();
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
    EXPECT_EQ(response.payload().tensors().count("propose_probs"), 0u);
    EXPECT_EQ(response.payload().tensors().count("propose_hidden"), 0u);
    for (auto dtype : {torch::kFloat32, torch::kFloat16, torch::kBFloat16}) {
        result.propose_probs  = torch::empty({0}, torch::TensorOptions().dtype(dtype));
        result.propose_hidden = torch::empty({2, 0}, torch::TensorOptions().dtype(dtype));
        ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
        EXPECT_EQ(response.payload().tensors().count("propose_tokens"), 0u);
        EXPECT_EQ(response.payload().tensors().count("propose_probs"), 0u);
        EXPECT_EQ(response.payload().tensors().count("propose_hidden"), 0u);
        EXPECT_TRUE(response.payload().has_first_generate_token());
    }
}

TEST_F(PrefillResultStoreTest, PromptLogitsPreserveTensorTypesRangeAndOptionalTargets) {
    EXPECT_EQ(SideChannelPayloadPB::kMultimodalLengthsFieldNumber, 13);
    EXPECT_EQ(SideChannelPayloadPB::kPromptLogitsFieldNumber, 14);
    auto result           = data();
    result.prompt_logits  = PromptLogitsOutput{};
    auto& scores          = *result.prompt_logits;
    scores.topk_logprobs  = torch::ones({2, 3}, torch::kFloat32);
    scores.topk_token_ids = torch::ones({2, 3}, torch::kInt32);
    scores.start_pos      = 2;
    scores.end_pos        = 4;
    P2PConnectorStartLoadResponsePB response;
    for (bool targets : {false, true}) {
        scores.target_logprobs = targets ? torch::ones({2}, torch::kFloat32) : torch::Tensor{};
        ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
        P2PConnectorStartLoadResponsePB received;
        ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
        ASSERT_TRUE(received.payload().has_prompt_logits());
        const auto& pb = received.payload().prompt_logits();
        EXPECT_EQ(pb.topk_logprobs().data_type(), TensorPB::FP32);
        EXPECT_EQ(pb.topk_token_ids().data_type(), TensorPB::INT32);
        EXPECT_EQ(pb.topk_token_ids().int32_data().size(), 6 * sizeof(int32_t));
        EXPECT_EQ(pb.start_pos(), 2);
        EXPECT_EQ(pb.end_pos(), 4);
        EXPECT_EQ(pb.has_target_logprobs(), targets);
    }
    result.prompt_logits.reset();
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
    EXPECT_FALSE(response.payload().has_prompt_logits());
}

TEST_F(PrefillResultStoreTest, SerializationFailureClearsPartialPayload) {
    auto result          = data();
    result.propose_probs = torch::ones({2}, torch::kInt64);
    P2PConnectorStartLoadResponsePB response;
    EXPECT_FALSE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
    EXPECT_FALSE(response.has_payload());
}

TEST_F(PrefillResultStoreTest, SideChannelCarriesPrefillFrontendMetrics) {
    PrefillResultStore::SideChannelData data;
    data.frontend_context_token_num                  = 3;
    data.frontend_context_token_num_with_cache       = 5;
    data.frontend_context_execute_time_us            = 7;
    data.frontend_context_execute_time_with_cache_us = 11;
    P2PConnectorStartLoadResponsePB response;
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(data, response).ok());
    EXPECT_EQ(response.payload().frontend_context_token_num(), 3);
    EXPECT_EQ(response.payload().frontend_context_token_num_with_cache(), 5);
    EXPECT_EQ(response.payload().frontend_context_execute_time_us(), 7);
    EXPECT_EQ(response.payload().frontend_context_execute_time_with_cache_us(), 11);
}

TEST_F(PrefillResultStoreTest, SideChannelCarriesEngramPromptTail) {
    auto result = data();
    P2PConnectorStartLoadResponsePB empty_response;
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, empty_response).ok());
    EXPECT_EQ(empty_response.payload().tensors().count("engram_prompt_tail"), 0u);

    result.engram_prompt_tail = {10, 111, 112, 20};
    P2PConnectorStartLoadResponsePB response;
    ASSERT_TRUE(PrefillResultStore::fillStartLoadResponsePayload(result, response).ok());
    P2PConnectorStartLoadResponsePB received;
    ASSERT_TRUE(received.ParseFromString(response.SerializeAsString()));
    auto it = received.payload().tensors().find("engram_prompt_tail");
    ASSERT_NE(it, received.payload().tensors().end());
    const auto& tensor_pb = it->second.tensor();
    EXPECT_EQ(tensor_pb.data_type(), TensorPB::INT32);
    ASSERT_EQ(tensor_pb.int32_data().size(), 4 * sizeof(int32_t));
    int32_t decoded[4] = {};
    std::memcpy(decoded, tensor_pb.int32_data().data(), sizeof(decoded));
    EXPECT_EQ((std::vector<int32_t>{decoded[0], decoded[1], decoded[2], decoded[3]}),
              (std::vector<int32_t>{10, 111, 112, 20}));
}

}  // namespace rtp_llm
