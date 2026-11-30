#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <spawn.h>
#include <sys/wait.h>
#include <pybind11/embed.h>
#include <torch/extension.h>
#include <unistd.h>
#include "torch/all.h"
#include "gtest/gtest.h"
#include "rtp_llm/cpp/distribute/CpuTpBroadcaster.h"

extern char** environ;

// The ROCm compiler wrapper drops -fno-access-control. These existing
// executor policy fixtures intentionally inspect protected engine/stream state.
#define protected public
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"
#include "rtp_llm/cpp/observability/ExecutionRecorder.h"
#include "rtp_llm/cpp/utils/Logger.h"
#include "alog/Configurator.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/context_parallel/ZigzagProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/normal_engine/HiddenStateCapturePolicy.h"

#define private public
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#undef protected
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include <ATen/cuda/CUDAContext.h>
#endif

namespace rtp_llm {

void registerExecCtxOps(pybind11::module& m);

using namespace std;
namespace spec = speculative;

TEST(MtpExecutorPolicyTest, SpeculativePrefillCPRequiresPrefillRole) {
    PrefillCPConfig prefill_cp_config;
    prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_TRUE(MtpExecutor::speculativePrefillCPRoleIsValid(prefill_cp_config, RoleType::PREFILL));

    PrefillCPConfig decode_cp_config;
    decode_cp_config.method = CPRotateMethod::PREFILL_CP;
    EXPECT_FALSE(decode_cp_config.is_enabled());
    EXPECT_TRUE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::DECODE));

    // A split-enabled decode/colocated engine would conflate the two roles:
    // its proposal block would be fed through the prefill CP splitter.
    decode_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_FALSE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::DECODE));
    EXPECT_FALSE(MtpExecutor::speculativePrefillCPRoleIsValid(decode_cp_config, RoleType::PDFUSION));
}

TEST(MtpExecutorPolicyTest, DSparkPrefillRoleDisablesDraftGraphCapture) {
    // A DSpARK PREFILL worker only seeds the draft feature KV and never runs
    // the fixed-width decode proposal/commit; capturing those graphs there
    // wastes graph-pool memory and can OOM CP-RR startup.
    EXPECT_FALSE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::PREFILL));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::DECODE));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/true, RoleType::PDFUSION));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/false, RoleType::PREFILL));
    EXPECT_TRUE(MtpExecutor::dsparkDraftGraphAllowed(/*is_dspark=*/false, RoleType::DECODE));
}

TEST(MtpExecutorPolicyTest, MtpInputHiddenSizeDerivesCheckedHyperConnectionWidth) {
    ModelConfig config;
    config.hidden_size = 8;
    config.hc_mult     = 4;
    EXPECT_EQ(config.getMtpInputHiddenSize(), 32);

    config.hidden_size = 0;
    EXPECT_THROW(config.getMtpInputHiddenSize(), std::runtime_error);
    config.hidden_size = 8;
    config.hc_mult     = 0;
    EXPECT_THROW(config.getMtpInputHiddenSize(), std::runtime_error);
    config.hc_mult = std::numeric_limits<int64_t>::max();
    EXPECT_THROW(config.getMtpInputHiddenSize(), std::runtime_error);
}

TEST(MtpExecutorPolicyTest, CpRestoreSnapshotOwnsMutableHostInput) {
    auto         input_lengths = torch::tensor({3683}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
    TensorHolder holder;
    auto         snapshot = MtpExecutor::snapshotMutableHostInputToCuda(input_lengths, holder);

    ASSERT_TRUE(snapshot.is_cuda());
    ASSERT_EQ(holder.tensors.size(), 1);
    ASSERT_TRUE(holder.tensors.front().is_pinned());
    ASSERT_NE(holder.tensors.front().data_ptr(), input_lengths.data_ptr());
    input_lengths.fill_(922);
    EXPECT_EQ(holder.tensors.front().item<int32_t>(), 3683);
    EXPECT_EQ(snapshot.cpu().item<int32_t>(), 3683);

    auto device_input    = input_lengths.to(torch::kCUDA);
    auto device_snapshot = MtpExecutor::snapshotMutableHostInputToCuda(device_input, holder);
    EXPECT_EQ(device_snapshot.data_ptr(), device_input.data_ptr());
    EXPECT_EQ(holder.tensors.size(), 1);
}

TEST(MtpExecutorPolicyTest, HybridCacheWaitsBeforeReadingNextRoundHostState) {
    EXPECT_FALSE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/false, /*drop_broad_sync=*/false, /*linear_attention=*/true));
    EXPECT_TRUE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/true, /*drop_broad_sync=*/false, /*linear_attention=*/false));
    EXPECT_FALSE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/true, /*drop_broad_sync=*/true, /*linear_attention=*/false));
    EXPECT_TRUE(MtpExecutor::mustWaitBeforeStreamPreparation(
        /*stream_async=*/true, /*drop_broad_sync=*/true, /*linear_attention=*/true));
    EXPECT_FALSE(MtpExecutor::mustWaitBeforeStreamPreparation(/*stream_async=*/true,
                                                              /*drop_broad_sync=*/true,
                                                              /*linear_attention=*/true,
                                                              /*cache_snapshot_ready=*/true));
}

TEST(MtpExecutorPolicyTest, MtpSequenceUpperBoundChainsUntilBookkeepingCatchesUp) {
    constexpr int width      = 8;
    const int     first_next = MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                               /*pending=*/false, /*previous_next_bound=*/-1, /*host_seq_len=*/96)
                           + width;
    const int second_next = MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                                /*pending=*/true, /*previous_next_bound=*/first_next, /*host_seq_len=*/96)
                            + width;
    const int third_next = MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                               /*pending=*/true, /*previous_next_bound=*/second_next, /*host_seq_len=*/96)
                           + width;
    EXPECT_EQ(104, first_next);
    EXPECT_EQ(112, second_next);
    EXPECT_EQ(120, third_next);
    EXPECT_EQ(96,
              MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                  /*pending=*/false, /*previous_next_bound=*/third_next, /*host_seq_len=*/96));
    EXPECT_EQ(96,
              MtpExecutor::selectMtpPreviousSeqLenUpperBound(
                  /*pending=*/true, /*previous_next_bound=*/-1, /*host_seq_len=*/96));
}

TEST(MtpExecutorPolicyTest, DSparkPositionStateAdvancesByAcceptedLength) {
    auto verify_positions = torch::tensor(
        {10, 20, 30, 11, 21, 31, 12, 22, 32, 13, 23, 33, 100, 200, 300, 101, 201, 301, 102, 202, 302, 103, 203, 303},
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto accept_len = torch::tensor({2, 4}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto next_positions =
        MtpExecutor::advanceDSparkPositionIds(verify_positions, accept_len, /*batch_size=*/2, /*verify_width=*/4);

    EXPECT_TRUE(
        torch::equal(next_positions.reshape({-1}).cpu(), torch::tensor({12, 22, 32, 104, 204, 304}, torch::kInt32)));
    EXPECT_TRUE(next_positions.is_cuda());
}

TEST(MtpExecutorPolicyTest, TorchSpecDSparkGammaFiveAndSevenAdvanceEveryAcceptedLength) {
    for (const int32_t gamma: {5, 7}) {
        SCOPED_TRACE(gamma);
        constexpr int64_t batch_size      = 2;
        constexpr int64_t position_factor = 3;
        const int64_t     verify_width    = gamma + 1;
        auto verify_positions = torch::arange(0,
                                              batch_size * verify_width * position_factor,
                                              torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        for (int32_t accepted_draft = 0; accepted_draft <= gamma; ++accepted_draft) {
            // accept_len includes the bonus/replacement target token, hence
            // every accepted_draft count advances by one through gamma + 1.
            auto accept_len = torch::tensor({accepted_draft + 1, gamma - accepted_draft + 1},
                                            torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
            auto next = MtpExecutor::advanceDSparkPositionIds(verify_positions, accept_len, batch_size, verify_width);
            auto expected = torch::tensor(std::vector<int32_t>{accepted_draft + 1,
                                             accepted_draft + 2,
                                             accepted_draft + 3,
                                             static_cast<int32_t>(verify_width * position_factor + gamma
                                                                  - accepted_draft + 1),
                                             static_cast<int32_t>(verify_width * position_factor + gamma
                                                                  - accepted_draft + 2),
                                             static_cast<int32_t>(verify_width * position_factor + gamma
                                                                  - accepted_draft + 3)},
                                          torch::kInt32);
            EXPECT_TRUE(torch::equal(next.reshape({-1}).cpu(), expected));
            EXPECT_TRUE(next.is_cuda());
        }
    }
}

struct MtpExecutorTestConfig {
    size_t  max_seq_len            = 2048;
    size_t  vocab_size             = 4;
    size_t  num_layers             = 1;
    size_t  gen_num_per_cycle      = 4;
    size_t  vocab_size_override    = 0;  // 0 means use vocab_size
    int64_t mm_position_ids_style  = 0;
    int     position_id_len_factor = 1;
    int     tp_size                = 1;

    SpeculativeType sp_type                   = SP_TYPE_MTP;
    std::string     dynamic_k_schedule        = "";
    int64_t         dspark_mask_token_id      = -1;
    RoleType        role_type                 = RoleType::PDFUSION;
    bool            enable_batch_record       = false;
    double          record_decode_sample_rate = 1.0;
};

template<typename T>
struct TestDataHolder {
    queue<T> test_data;

    T get() {
        if (test_data.empty()) {
            throw std::runtime_error("[test] Test data is empty");
        }

        T res = test_data.front();
        test_data.pop();
        return res;
    }

    void push(const T& res) {
        test_data.push(res);
    }

    void push(const vector<T>& res) {
        for (const auto& r : res) {
            test_data.push(r);
        }
    }
};

template<typename T>
vector<T> createRandomVector(size_t size, int max_val) {
    std::random_device                rd;
    std::mt19937                      gen(rd());
    std::uniform_real_distribution<T> dis(0.0, max_val);
    vector<T>                         vec(size);
    for (size_t i = 0; i < size; i++) {
        vec[i] = dis(gen);
    }
    return vec;
}

// for int type, use uniform_int_distribution
vector<int> createRandomVector(size_t size, int max_val) {
    std::random_device                 rd;
    std::mt19937                       gen(rd());
    std::uniform_int_distribution<int> dis(0, max_val);
    vector<int>                        vec(size);
    for (size_t i = 0; i < size; i++) {
        vec[i] = dis(gen);
    }
    return vec;
}

void checkTensorEqual(const torch::Tensor& t1, const torch::Tensor& t2) {
    bool t1_empty = !t1.defined() || t1.numel() == 0;
    bool t2_empty = !t2.defined() || t2.numel() == 0;
    if (t1_empty && t2_empty)
        return;
    if (t1_empty || t2_empty) {
        string t1_info = t1_empty ? "t1 is empty" : "t1 size: " + to_string(t1.numel());
        string t2_info = t2_empty ? "t2 is empty" : "t2 size: " + to_string(t2.numel());
        throw std::runtime_error("[test] Tensor mismatch: " + t1_info + " " + t2_info);
    }
    auto a = t1.cpu().contiguous();
    auto b = t2.cpu().contiguous();
    EXPECT_TRUE(torch::equal(a, b)) << "Tensors are not equal:\n" << a << "\nvs\n" << b;
}

template<typename T>
vector<T> toVec(const torch::Tensor& t) {
    auto c = t.cpu().contiguous();
    return vector<T>(c.data_ptr<T>(), c.data_ptr<T>() + c.numel());
}

template<typename T>
vector<T> catVectors(const vector<vector<T>>& vectors) {
    vector<T> result;
    for (const auto& vec : vectors) {
        result.insert(result.end(), vec.begin(), vec.end());
    }
    return result;
}

class FakeModel: public ModelBase {
public:
    FakeModel() = default;
    std::function<void(GptModelInputs&)> forward_hook;

    FakeModel(const GptModelInitParams& params) {
        weights_  = params.weights;
        model_id_ = params.model_id;
    }

    GptModelOutputs forward(const GptModelInputs& inputs) override {
        return forwardImpl(inputs, /*is_continuation=*/false);
    }

    GptModelOutputs forwardDecodeContinuation(const GptModelInputs& inputs) override {
        return forwardImpl(inputs, /*is_continuation=*/true);
    }

    GptModelOutputs forwardImpl(const GptModelInputs& inputs, bool is_continuation) {
        if (!skip_input_check_) {
            checkInputs(inputs);
        }
        if (!expected_target_verify_.empty()) {
            EXPECT_EQ(inputs.is_target_verify, expected_target_verify_.front());
            expected_target_verify_.pop();
        }
        if (is_continuation) {
            ++decode_continuation_count_;
            call_methods_.push_back("forwardDecodeContinuation");
        } else {
            call_methods_.push_back("forward");
        }
        if (forward_trace_ != nullptr) {
            forward_trace_->push_back(is_continuation ? forward_trace_label_ + ".continuation" : forward_trace_label_);
        }
        if (post_forward_combo_tokens_.defined()) {
            auto& mutable_inputs        = const_cast<GptModelInputs&>(inputs);
            mutable_inputs.combo_tokens = post_forward_combo_tokens_;
            mutable_inputs.input_lengths.copy_(post_forward_input_lengths_);
        }
        if (forward_hook) {
            forward_hook(const_cast<GptModelInputs&>(inputs));
        }
        ++forward_count_;
        recordEvent(is_continuation ? "decode_continuation" : "forward");
        if (forward_observer_) {
            forward_observer_();
        }
        return output_holder.get();
    }

    void loadMtpIndexerTopk(const torch::Tensor& topk) override {
        loaded_indexer_seed_ = topk.clone();
    }

    torch::Tensor snapshotMtpIndexerTopk(int64_t batch_size) override {
        return indexer_snapshot_.narrow(0, 0, batch_size);
    }

    torch::Tensor loaded_indexer_seed_;
    torch::Tensor indexer_snapshot_;

    size_t forwardCount() const {
        return forward_count_;
    }

    size_t decodeContinuationCount() const {
        return decode_continuation_count_;
    }

    const std::vector<std::string>& callMethods() const {
        return call_methods_;
    }

    std::string waitCacheStorePublication() override {
        recordEvent("wait_publication");
        if (publication_observer_) {
            publication_observer_();
        }
        if (publication_exception_) {
            std::rethrow_exception(publication_exception_);
        }
        return publication_error_;
    }

    std::function<std::optional<bool>(bool)> host_status_reducer;
    std::optional<bool>                      reduceSpeculativeTargetPrepareStatus(bool local_ok) override {
        return host_status_reducer ? host_status_reducer(local_ok) : std::nullopt;
    }

    bool hasSpeculativeTargetCommitHooks() const override {
        return speculative_target_commit_enabled_;
    }

    std::string prepareSpeculativeTargetCommit(const torch::Tensor& accept_len) override {
        if (!speculative_target_commit_enabled_) {
            return {};
        }
        recordEvent("prepare_target_commit");
        prepared_accept_len_ = accept_len.cpu().contiguous();
        if (speculative_target_prepare_throws_) {
            throw std::runtime_error("injected prepare exception");
        }
        return speculative_target_prepare_error_;
    }

    std::string finishSpeculativeTargetCommit(bool commit) override {
        if (!speculative_target_commit_enabled_) {
            return {};
        }
        recordEvent(commit ? "commit_target" : "abort_target");
        if (commit) {
            ++speculative_target_commit_count_;
            speculative_target_state_committed_ = true;
            speculative_target_undo_retained_   = true;
            if (speculative_target_commit_throws_) {
                throw std::runtime_error("injected commit exception");
            }
            return {};
        } else {
            ++speculative_target_abort_count_;
            speculative_target_state_committed_ = false;
            speculative_target_undo_retained_   = false;
            return {};
        }
    }

    std::string finalizeSpeculativeTargetCommit() override {
        if (!speculative_target_commit_enabled_) {
            return {};
        }
        recordEvent("finalize_target");
        ++speculative_target_finalize_count_;
        speculative_target_undo_retained_ = false;
        return {};
    }

    void enableSpeculativeTargetCommit(std::string prepare_error = {}) {
        speculative_target_commit_enabled_ = true;
        speculative_target_prepare_error_  = std::move(prepare_error);
    }

    void setSpeculativeTargetPrepareThrows(bool enabled) {
        speculative_target_prepare_throws_ = enabled;
    }

    void setSpeculativeTargetCommitThrows(bool enabled) {
        speculative_target_commit_throws_ = enabled;
    }

    bool speculativeTargetStateCommitted() const {
        return speculative_target_state_committed_;
    }

    bool speculativeTargetUndoRetained() const {
        return speculative_target_undo_retained_;
    }

    const torch::Tensor& preparedAcceptLen() const {
        return prepared_accept_len_;
    }

    size_t speculativeTargetCommitCount() const {
        return speculative_target_commit_count_;
    }

    size_t speculativeTargetAbortCount() const {
        return speculative_target_abort_count_;
    }

    size_t speculativeTargetFinalizeCount() const {
        return speculative_target_finalize_count_;
    }

    void setPublicationResult(std::string error) {
        publication_error_ = std::move(error);
    }

    void setPublicationException(std::exception_ptr exception) {
        publication_exception_ = std::move(exception);
    }

    void setPublicationObserver(std::function<void()> observer) {
        publication_observer_ = std::move(observer);
    }

    void setEventLog(std::shared_ptr<std::vector<std::string>> events, std::string name) {
        event_log_  = std::move(events);
        event_name_ = std::move(name);
    }

    std::optional<std::string> takeDeferredHiddenStateCaptureError() override {
        if (deferred_hidden_state_capture_error_.has_value() && forward_trace_ != nullptr) {
            forward_trace_->push_back(forward_trace_label_ + ".capture_error_taken");
        }
        return std::exchange(deferred_hidden_state_capture_error_, std::nullopt);
    }

    void setDeferredHiddenStateCaptureError(std::string error_message) {
        deferred_hidden_state_capture_error_ = std::move(error_message);
    }

    void prepareAttentionInputs(const GptModelInputs& inputs) override {
        if (input_observer_) {
            input_observer_(inputs);
        }
        ++prepare_attention_count_;
        recordEvent("prepare_attention");
        if (prepare_input_holder.test_data.empty()) {
            return;
        }
        GptModelInputs expected_inputs = prepare_input_holder.get();
        checkTensorField("prepared input_lengths", inputs.input_lengths, expected_inputs.input_lengths);
        checkTensorField("prepared sequence_lengths", inputs.sequence_lengths, expected_inputs.sequence_lengths);
        checkTensorField("prepared prefix_lengths", inputs.prefix_lengths, expected_inputs.prefix_lengths);
        checkTensorField("prepared sequence_lengths_plus_1",
                         inputs.sequence_lengths_plus_1,
                         expected_inputs.sequence_lengths_plus_1);
        checkTensorField("prepared lm_output_indexes", inputs.lm_output_indexes, expected_inputs.lm_output_indexes);
    }

    void checkTensorField(const char* name, const torch::Tensor& actual, const torch::Tensor& expected) {
        RTP_LLM_LOG_INFO("check %s", name);
        checkTensorEqual(actual, expected);
    }

    void checkInputs(const GptModelInputs& inputs) {
        if (input_observer_) {
            input_observer_(inputs);
        }
        GptModelInputs expected_inputs = input_holder.get();
        if (expected_is_target_verify_.has_value()) {
            EXPECT_EQ(inputs.is_target_verify, expected_is_target_verify_.value());
        }
        checkTensorField("combo_tokens", inputs.combo_tokens, expected_inputs.combo_tokens);
        checkTensorField("input_lengths", inputs.input_lengths, expected_inputs.input_lengths);
        checkTensorField("sequence_lengths", inputs.sequence_lengths, expected_inputs.sequence_lengths);
        checkTensorField("prefix_lengths", inputs.prefix_lengths, expected_inputs.prefix_lengths);
        checkTensorField("lm_output_indexes", inputs.lm_output_indexes, expected_inputs.lm_output_indexes);
        checkTensorField("last_hidden_states", inputs.last_hidden_states, expected_inputs.last_hidden_states);
        checkTensorField("combo_position_ids", inputs.combo_position_ids, expected_inputs.combo_position_ids);
        EXPECT_EQ(inputs.skip_lm_head, expected_inputs.skip_lm_head);
        EXPECT_EQ(inputs.capture_hidden_states, expected_inputs.capture_hidden_states);
    }

    void setOutputs(const vector<GptModelOutputs>& outputs) {
        output_holder.push(outputs);
    }

    void setInputs(const vector<GptModelInputs>& inputs) {
        input_holder.push(inputs);
    }

    void setInputObserver(std::function<void(const GptModelInputs&)> observer) {
        input_observer_ = std::move(observer);
    }

    void setPrepareInputs(const vector<GptModelInputs>& inputs) {
        prepare_input_holder.push(inputs);
    }

    void expectTargetVerify(bool expected) {
        expected_is_target_verify_ = expected;
    }

    bool hasPendingPrepareInputs() const {
        return !prepare_input_holder.test_data.empty();
    }

    size_t prepareAttentionCount() const {
        return prepare_attention_count_;
    }

    // Test stand-in for the shared MTP hidden buffer view (CP-local or DSpARK aux rows).
    void setMtpTargetHiddenStates(torch::Tensor rows) {
        mtp_target_hidden_rows_ = std::move(rows);
    }

    torch::Tensor getMtpTargetHiddenStates(int64_t num_tokens) override {
        mtp_hidden_requests.push_back(num_tokens);
        if (!mtp_target_hidden_rows_.defined()) {
            return torch::Tensor();
        }
        if (num_tokens < 0) {
            return mtp_target_hidden_rows_;
        }
        RTP_LLM_CHECK_WITH_INFO(num_tokens <= mtp_target_hidden_rows_.size(0),
                                "test MTP target hidden request exceeds local rows");
        return mtp_target_hidden_rows_.slice(0, 0, num_tokens);
    }

    bool hasMtpTargetHiddenBuffer() const override {
        return mtp_target_hidden_rows_.defined();
    }

    void setMtpLastHiddenStates(torch::Tensor rows) {
        mtp_last_hidden_rows_ = std::move(rows);
    }

    torch::Tensor getMtpLastHiddenStates(int64_t num_tokens) override {
        if (!mtp_last_hidden_rows_.defined()) {
            return torch::Tensor();
        }
        if (num_tokens < 0) {
            return mtp_last_hidden_rows_;
        }
        RTP_LLM_CHECK_WITH_INFO(num_tokens <= mtp_last_hidden_rows_.size(0),
                                "test MTP last-hidden request exceeds per-request rows");
        return mtp_last_hidden_rows_.slice(0, 0, num_tokens);
    }

    void setPostForwardInputMutation(torch::Tensor combo_tokens, torch::Tensor input_lengths) {
        post_forward_combo_tokens_  = std::move(combo_tokens);
        post_forward_input_lengths_ = std::move(input_lengths);
    }

    void setSkipInputCheck(bool skip_input_check) {
        skip_input_check_ = skip_input_check;
    }

    void setSupportsDirectTargetVerifyReplay(bool supported) {
        supports_direct_target_verify_ = supported;
    }

    void setSupportsDirectDraftPrefillReplay(bool supported) {
        supports_direct_draft_prefill_ = supported;
    }

    bool supportsDirectTargetVerifyReplay(size_t /*batch_size*/, size_t /*tokens_per_bs*/) const override {
        return supports_direct_target_verify_;
    }

    bool supportsDirectDraftPrefillReplay(size_t /*batch_size*/, size_t /*tokens_per_bs*/) const override {
        return supports_direct_draft_prefill_;
    }

    void setExpectedTargetVerify(const vector<bool>& expected) {
        for (bool value : expected) {
            expected_target_verify_.push(value);
        }
    }

    bool hasPendingTargetVerify() const {
        return !expected_target_verify_.empty();
    }

    void setForwardTrace(vector<string>* trace, string label) {
        forward_trace_       = trace;
        forward_trace_label_ = std::move(label);
    }

    void setForwardObserver(std::function<void()> observer) {
        forward_observer_ = std::move(observer);
    }

    std::vector<int64_t> mtp_hidden_requests;

private:
    void recordEvent(const char* event) {
        if (event_log_) {
            event_log_->push_back(event_name_ + "." + event);
        }
    }

    TestDataHolder<GptModelInputs>             input_holder;
    TestDataHolder<GptModelInputs>             prepare_input_holder;
    TestDataHolder<GptModelOutputs>            output_holder;
    torch::Tensor                              mtp_target_hidden_rows_;
    torch::Tensor                              mtp_last_hidden_rows_;
    torch::Tensor                              post_forward_combo_tokens_;
    torch::Tensor                              post_forward_input_lengths_;
    queue<bool>                                expected_target_verify_;
    vector<string>*                            forward_trace_ = nullptr;
    string                                     forward_trace_label_;
    bool                                       skip_input_check_              = false;
    bool                                       supports_direct_target_verify_ = false;
    bool                                       supports_direct_draft_prefill_ = false;
    size_t                                     forward_count_                 = 0;
    size_t                                     decode_continuation_count_ = 0;
    std::vector<std::string>                   call_methods_;
    std::optional<bool>                        expected_is_target_verify_;
    std::optional<std::string>                 deferred_hidden_state_capture_error_;
    std::string                                publication_error_;
    std::exception_ptr                         publication_exception_;
    std::function<void()>                      publication_observer_;
    std::function<void()>                      forward_observer_;
    std::function<void(const GptModelInputs&)> input_observer_;
    std::shared_ptr<std::vector<std::string>>  event_log_;
    std::string                                event_name_;
    size_t                                     prepare_attention_count_            = 0;
    bool                                       speculative_target_commit_enabled_  = false;
    bool                                       speculative_target_prepare_throws_  = false;
    bool                                       speculative_target_commit_throws_   = false;
    bool                                       speculative_target_state_committed_ = false;
    bool                                       speculative_target_undo_retained_   = false;
    std::string                                speculative_target_prepare_error_;
    torch::Tensor                              prepared_accept_len_;
    size_t                                     speculative_target_commit_count_   = 0;
    size_t                                     speculative_target_abort_count_    = 0;
    size_t                                     speculative_target_finalize_count_ = 0;
};

class FakeFastTopKSampler: public spec::FastTopKSampler {
public:
    FakeFastTopKSampler(): spec::FastTopKSampler(torch::Tensor()) {}

    spec::FastTopKSamplerOutput forward(const torch::Tensor& logits, int top_k = 1) override {
        ++forward_count_;
        if (!skip_input_check_) {
            checkInputs(logits);
        } else {
            last_logits_ = logits;
        }
        return output_holder.get();
    }

    size_t forwardCount() const {
        return forward_count_;
    }

    void checkInputs(const torch::Tensor& logits) {
        auto expected_logits = logits_holder.get();
        RTP_LLM_LOG_INFO("check fast_topk_sampler logits");
        checkTensorEqual(logits, expected_logits);
    }

    void setOutputs(const vector<spec::FastTopKSamplerOutput>& outputs) {
        output_holder.push(outputs);
    }

    void setInputs(const vector<torch::Tensor>& inputs) {
        logits_holder.push(inputs);
    }

    void setSkipInputCheck(bool skip) {
        skip_input_check_ = skip;
    }

    torch::Tensor popExpectedLogits() {
        return logits_holder.get();
    }

    const torch::Tensor& lastLogits() const {
        return last_logits_;
    }

private:
    TestDataHolder<torch::Tensor>               logits_holder;
    TestDataHolder<spec::FastTopKSamplerOutput> output_holder;
    size_t                                      forward_count_    = 0;
    bool                                        skip_input_check_ = false;
    torch::Tensor                               last_logits_;
};

class FakeSpeculativeSampler: public spec::SpeculativeSampler {
public:
    FakeSpeculativeSampler(size_t propose_step): spec::SpeculativeSampler(torch::Tensor(), propose_step) {}

    spec::SpeculativeSamplerOutput forward(const spec::SpeculativeSamplingParams& params,
                                           SamplerOutput&                         draft_sampler_output,
                                           SamplerOutput&                         target_sampler_output,
                                           size_t                                 effective_propose_step = 0) override {
        (void)draft_sampler_output;
        (void)target_sampler_output;
        (void)effective_propose_step;
        ++forward_count_;
        last_params = params;
        return output_holder.get();
    }

    spec::SpeculativeSamplingParams last_params;

    size_t forwardCount() const {
        return forward_count_;
    }

    void checkInputs(const std::list<GenerateStreamPtr>& streams,
                     SamplerOutput&                      draft_sampler_output,
                     SamplerOutput&                      target_sampler_output) {
        auto [expected_draft_sampler_input, expected_target_sampler_input] = input_holder.get();
        RTP_LLM_LOG_INFO("check draft_sampler_output.token_ids");
        checkTensorEqual(draft_sampler_output.token_ids, expected_draft_sampler_input.token_ids);
        RTP_LLM_LOG_INFO("check draft_sampler_output.all_probs");
        checkTensorEqual(draft_sampler_output.all_probs, expected_draft_sampler_input.all_probs);
        RTP_LLM_LOG_INFO("check target_sampler_output.all_probs");
        checkTensorEqual(target_sampler_output.all_probs, expected_target_sampler_input.all_probs);
    }

    void setOutputs(const vector<spec::SpeculativeSamplerOutput>& outputs) {
        output_holder.push(outputs);
    }

    void setInputs(const pair<SamplerOutput, SamplerOutput>& inputs) {
        input_holder.push(inputs);
    }

private:
    TestDataHolder<pair<SamplerOutput, SamplerOutput>> input_holder;
    TestDataHolder<spec::SpeculativeSamplerOutput>     output_holder;
    size_t                                             forward_count_ = 0;
};

class FakeSampler: public Sampler {
public:
    FakeSampler(const SamplerInitParams& params): Sampler(params) {}

    SamplerOutput forward(const SamplerInputs& inputs) override {
        ++forward_count_;
        if (inputs.logits_processor_states_ptr) {
            inputs.logits_processor_states_ptr->batchProcess(inputs);
        }
        checkInputs(inputs);
        return output_holder.get();
    }

    size_t forwardCount() const {
        return forward_count_;
    }

    void checkInputs(const SamplerInputs& inputs) {
        auto expected_inputs = input_holder.get();
        RTP_LLM_LOG_INFO("check sampler logits");
        checkTensorEqual(inputs.logits, expected_inputs.logits);
    }

    void setInputs(const vector<SamplerInputs>& inputs) {
        input_holder.push(inputs);
    }

    void setOutputs(const vector<SamplerOutput>& outputs) {
        output_holder.push(outputs);
    }

private:
    TestDataHolder<SamplerInputs> input_holder;
    TestDataHolder<SamplerOutput> output_holder;
    size_t                        forward_count_ = 0;
};

class RejectDraftTokenSpecProcessor: public BaseLogitsProcessor {
public:
    explicit RejectDraftTokenSpecProcessor(int32_t rejected_token, int64_t accepted_token_len):
        rejected_token_(rejected_token), accepted_token_len_(accepted_token_len) {}

    std::optional<ErrorInfo> process(const SamplerInputs& inputs, size_t start_idx, size_t finish_idx) override {
        inputs.logits.narrow(0, start_idx, finish_idx - start_idx).fill_(BaseLogitsProcessor::neg_inf);
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t num_new_tokens) override {
        accepted_token_len_ += num_new_tokens;
        return std::nullopt;
    }

    bool isStateful() const override {
        return true;
    }

    int64_t acceptedTokenLen() const override {
        return accepted_token_len_;
    }

    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::SPEC_VERIFY, {}};
    }

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        {
            std::lock_guard<std::mutex> lock(observation_mutex_);
            invocation_thread_id_ = std::this_thread::get_id();
            observed_draft_tokens_.clear();
            if (request.draft_tokens != nullptr && request.propose_step > 0) {
                observed_draft_tokens_.assign(request.draft_tokens, request.draft_tokens + request.propose_step);
            }
        }
        if (request.propose_step <= 0 || request.bitmask_cpu_out == nullptr) {
            return ErrorResult<int>(int(request.propose_step));
        }
        std::fill_n(request.bitmask_cpu_out,
                    static_cast<size_t>(request.propose_step + 1) * request.bitmask_size_int32,
                    SpecLogitsProcessorRequest::kBitmaskAllowAll);
        if (request.bitmask_size_int32 > 0 && rejected_token_ >= 0
            && static_cast<size_t>(rejected_token_) < request.vocab_size) {
            request.bitmask_cpu_out[rejected_token_ / 32] &= ~(1u << (rejected_token_ % 32));
        }
        if (request.draft_tokens != nullptr && request.draft_tokens[0] == rejected_token_) {
            return ErrorResult<int>(0);
        }
        return ErrorResult<int>(int(request.propose_step));
    }

    std::thread::id invocationThreadId() const {
        std::lock_guard<std::mutex> lock(observation_mutex_);
        return invocation_thread_id_;
    }

    std::vector<int32_t> observedDraftTokens() const {
        std::lock_guard<std::mutex> lock(observation_mutex_);
        return observed_draft_tokens_;
    }

private:
    int32_t rejected_token_;
    int64_t accepted_token_len_;

    mutable std::mutex   observation_mutex_;
    std::thread::id      invocation_thread_id_;
    std::vector<int32_t> observed_draft_tokens_;
};

class TestableMtpExecutor: public MtpExecutor {
public:
    using MtpExecutor::MtpExecutor;
    using MtpExecutor::asyncPrepareAllowed;
    using MtpExecutor::prepareAndCommitSpeculativeTargetState;
    using MtpExecutor::reduceSpeculativeTargetPrepareStatus;
    using MtpExecutor::rendezvousSpeculativeTargetPhaseStatus;
    using MtpExecutor::rendezvousSpeculativeTargetSamplingStatus;
    using MtpExecutor::runTargetVerifyForward;
    using MtpExecutor::validateSpeculativeTargetExecutionPolicy;
};

TEST(MtpExecutorPolicyTest, TargetHooksDisableSpeculativeAsyncPrepare) {
    EXPECT_TRUE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/true, /*target_commit_hooks=*/false));
    EXPECT_FALSE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/true, /*target_commit_hooks=*/true));
    EXPECT_FALSE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/false, /*target_commit_hooks=*/false));
    EXPECT_FALSE(TestableMtpExecutor::asyncPrepareAllowed(/*requested=*/false, /*target_commit_hooks=*/true));
}

TEST(MtpExecutorPolicyTest, TargetHooksRejectEplbBeforeForward) {
    EXPECT_TRUE(TestableMtpExecutor::validateSpeculativeTargetExecutionPolicy(
                    /*target_commit_hooks=*/false, /*eplb_enabled=*/true)
                    .ok());
    EXPECT_TRUE(TestableMtpExecutor::validateSpeculativeTargetExecutionPolicy(
                    /*target_commit_hooks=*/true, /*eplb_enabled=*/false)
                    .ok());
    const auto unsupported = TestableMtpExecutor::validateSpeculativeTargetExecutionPolicy(
        /*target_commit_hooks=*/true, /*eplb_enabled=*/true);
    EXPECT_EQ(unsupported.code(), absl::StatusCode::kFailedPrecondition);
    EXPECT_NE(std::string(unsupported.message()).find("do not yet support EPLB"), std::string::npos);
}

struct MtpExecutorComponents {
    std::unique_ptr<TestableMtpExecutor>    executor;
    std::unique_ptr<FakeModel>              fake_target_model;
    std::unique_ptr<FakeModel>              fake_draft_model;
    std::unique_ptr<FakeModel>              fake_draft_prefill_model;
    std::unique_ptr<FakeFastTopKSampler>    fake_fast_topk_sampler;
    std::unique_ptr<FakeSpeculativeSampler> fake_speculative_sampler;
    std::unique_ptr<FakeSampler>            fake_sampler;
    ModelConfig                             model_config;
    RuntimeConfig                           runtime_config;
    ResourceContext                         resource_context;
};

class ScopedMtpMetricsServing {
public:
    ScopedMtpMetricsServing() {
        if (const char* gate = std::getenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE")) {
            old_gate_ = gate;
        }
        ::unsetenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE");
        startKmonServiceStatus(nullptr);
        setKmonServiceServing(true);
    }
    ~ScopedMtpMetricsServing() {
        stopKmonServiceStatus();
        if (old_gate_) {
            ::setenv("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE", old_gate_->c_str(), 1);
        }
    }

private:
    std::optional<std::string> old_gate_;
};

class MtpExecutorTest: public DeviceTestBase {
public:
    void runMultiBatchDecode(bool use_mtp_hidden_buffer);

    GenerateStreamPtr createContextStream(const ModelConfig&     model_config,
                                          const RuntimeConfig&   runtime_config,
                                          const ResourceContext& resource_context,
                                          const vector<int>&     input_ids,
                                          int                    max_new_tokens = -1) {
        std::shared_ptr<GenerateInput> query = make_shared<GenerateInput>();
        query->input_ids       = torch::tensor(std::vector<int32_t>(input_ids.begin(), input_ids.end()), torch::kInt32);
        query->generate_config = make_shared<GenerateConfig>();
        if (max_new_tokens >= 0) {
            query->generate_config->max_new_tokens = max_new_tokens;
        }
        GenerateStreamPtr stream =
            make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        return stream;
    }

    GenerateStreamPtr createDecodeStream(const ModelConfig&          model_config,
                                         const RuntimeConfig&        runtime_config,
                                         const ResourceContext&      resource_context,
                                         const vector<int>&          input_ids,
                                         const StreamSpecUpdateInfo& spec_update_info) {
        GenerateStreamPtr stream = createContextStream(model_config, runtime_config, resource_context, input_ids);

        auto sp_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buffer->tokens = torch::tensor({-1, -1}, torch::kInt32).reshape({1, 2});

        stream->setSPOutputBuffer(sp_buffer);
        stream->specUpdate(spec_update_info);
        return stream;
    }

    void checkOutput(const GenerateStreamPtr& stream,
                     const vector<int>&       expect_token_ids,
                     const vector<int>&       expect_propose_tokens,
                     const vector<float>&     expect_all_probs,
                     const vector<float>&     expect_last_hidden_states) {
        auto token_ids = stream->getCompleteTokenIds()->completeTokenIdsVec(0);
        EXPECT_EQ(expect_token_ids, token_ids);

        auto sp_output_buffer = stream->getSPOutputBuffer();
        auto tokens           = sp_output_buffer->tokens;
        auto tokens_h         = tokens.cpu().clone();
        EXPECT_EQ(expect_propose_tokens, toVec<int>(tokens_h));

        auto all_probs   = sp_output_buffer->all_probs;
        auto all_probs_h = all_probs.is_cuda() ? all_probs.cpu() : all_probs;
        EXPECT_EQ(expect_all_probs, toVec<float>(all_probs_h));

        if (expect_last_hidden_states.size() > 0) {
            auto last_hidden_states   = sp_output_buffer->hidden_states;
            auto last_hidden_states_h = last_hidden_states.is_cuda() ? last_hidden_states.cpu() : last_hidden_states;
            EXPECT_EQ(expect_last_hidden_states, toVec<float>(last_hidden_states_h));
        } else {
            EXPECT_TRUE(!sp_output_buffer->hidden_states.defined());
        }
    }

    MtpExecutorComponents createMtpExecutorComponents(const MtpExecutorTestConfig& test_config,
                                                      const CacheConfig*           cache_config_override = nullptr) {
        CustomConfig               config;
        ModelConfig                model_config;
        RuntimeConfig              runtime_config;
        KVCacheConfig              kv_cache_config;
        ResourceContext            resource_context;
        SpeculativeExecutionConfig sp_config;

        model_config.max_seq_len                          = test_config.max_seq_len;
        model_config.vocab_size                           = test_config.vocab_size;
        model_config.num_layers                           = test_config.num_layers;
        model_config.attn_config.rope_config.index_factor = test_config.position_id_len_factor;
        sp_config.type                                    = test_config.sp_type;
        sp_config.gen_num_per_cycle                       = test_config.gen_num_per_cycle;
        sp_config.dynamic_k_schedule                      = test_config.dynamic_k_schedule;
        sp_config.sp_dspark_mask_token_id                 = test_config.dspark_mask_token_id;
        if (test_config.sp_type == SP_TYPE_DFLASH) {
            sp_config.sp_dspark_sample_from_anchor = false;
        }

        resource_context.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                                            /*block_num=*/10,
                                                                            /*tokens_per_block=*/2,
                                                                            rtp_llm::TYPE_INT8,
                                                                            /*local_head_num_kv=*/128,
                                                                            /*size_per_head=*/256));
        resource_context.role_type = test_config.role_type;

        EngineInitParams params = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
        // createEngineInitParams resets MM defaults; apply the requested style afterwards.
        model_config.mm_model_config.mm_position_ids_style              = test_config.mm_position_ids_style;
        params.model_config_.mm_model_config.mm_position_ids_style      = test_config.mm_position_ids_style;
        params.sp_config                                                = sp_config;
        params.pd_sep_config.role_type                                  = test_config.role_type;
        params.parallelism_config.role_type                             = test_config.role_type;
        params.parallelism_config.tp_size                               = test_config.tp_size;
        params.parallelism_config.world_size                            = test_config.tp_size;
        params.profiling_debug_logging_config.enable_batch_record       = test_config.enable_batch_record;
        params.profiling_debug_logging_config.record_decode_sample_rate = test_config.record_decode_sample_rate;
        if (test_config.vocab_size_override > 0) {
            params.model_config_.vocab_size = test_config.vocab_size_override;
        }

        ModelConfig score_cache_model_config   = params.model_config_;
        ModelConfig propose_cache_model_config = params.model_config_;
        score_cache_model_config.num_layers    = 1;
        propose_cache_model_config.num_layers  = 1;
        setDefaultMhaKVCacheSpecDescs(score_cache_model_config);
        setDefaultMhaKVCacheSpecDescs(propose_cache_model_config);

        KVCacheConfig test_kv_cache_config;
        test_kv_cache_config.test_block_num            = 10;
        test_kv_cache_config.seq_size_per_block        = 2;
        test_kv_cache_config.kernel_seq_size_per_block = 2;

        auto configure_cache_model = [](ModelConfig& cache_model_config) {
            cache_model_config.data_type                           = rtp_llm::TYPE_INT8;
            cache_model_config.attn_config.kv_head_num             = 128;
            cache_model_config.attn_config.size_per_head           = 256;
            cache_model_config.attn_config.tokens_per_block        = 2;
            cache_model_config.attn_config.kernel_tokens_per_block = 2;
            cache_model_config.attn_config.kv_cache_dtype          = KvCacheDataType::BASE;
        };
        configure_cache_model(score_cache_model_config);
        configure_cache_model(propose_cache_model_config);

        auto cache_sp_config              = sp_config;
        cache_sp_config.gen_num_per_cycle = 1;
        auto           cache_config       = CacheConfigCreator::createConfig(score_cache_model_config,
                                                             params.parallelism_config,
                                                             test_kv_cache_config,
                                                             cache_sp_config,
                                                             &propose_cache_model_config,
                                                             /*is_mtp=*/true,
                                                             /*is_eagle=*/false);
        const uint32_t local_block_num    = CacheConfigCreator::computeLocalBlockNum(cache_config,
                                                                                  score_cache_model_config,
                                                                                  params.runtime_config,
                                                                                  test_kv_cache_config,
                                                                                  params.parallelism_config,
                                                                                  /*warm_up_result=*/std::nullopt,
                                                                                  cache_sp_config);
        cache_config.finalizeBlockNums(local_block_num, params.runtime_config);

        if (cache_config_override != nullptr) {
            cache_config = *cache_config_override;
        }

        // Create propose model engine init params
        auto mtp_model_params   = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        auto mtp_params         = std::make_unique<EngineInitParams>(params);
        mtp_params->py_sp_model = py::none();
        if (test_config.sp_type == SP_TYPE_DSPARK) {
            auto       markov_options    = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
            const auto markov_vocab_size = static_cast<int64_t>(params.model_config_.vocab_size);
            mtp_params->gpt_weights.dspark_markov_w1 = torch::zeros({markov_vocab_size, 1}, markov_options);
            mtp_params->gpt_weights.dspark_markov_w2 = torch::zeros({markov_vocab_size, 1}, markov_options);
        }

        mtp_model_params->push_back(std::move(mtp_params));

        auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
            test_config.sp_type, sp_config.gen_num_per_cycle, std::move(mtp_model_params));

        // Create cache managers
        auto cache_manager = std::make_shared<KVCacheManager>(cache_config);
        cache_manager->init();

        // Create MtpExecutor
        auto executor = std::make_unique<TestableMtpExecutor>(params, propose_params, cache_manager);

        // Create fake models
        GptModelInitParams target_model_params(
            {params.gpt_weights,
             Executor::genModelDescription(
                 params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
             std::nullopt,
             params.model_id,
             params.parallelism_config});

        GptModelInitParams draft_model_params(
            {params.gpt_weights,
             Executor::genModelDescription(
                 params.model_config_, params.parallelism_config, params.eplb_config, params.moe_config),
             std::nullopt,
             params.model_id,
             params.parallelism_config});

        auto fake_target_model        = std::make_unique<FakeModel>(target_model_params);
        auto fake_draft_model         = std::make_unique<FakeModel>(draft_model_params);
        auto fake_draft_prefill_model = std::make_unique<FakeModel>(draft_model_params);
        auto fake_fast_topk_sampler   = std::make_unique<FakeFastTopKSampler>();
        auto fake_speculative_sampler = std::make_unique<FakeSpeculativeSampler>(sp_config.gen_num_per_cycle);
        auto fake_sampler             = std::make_unique<FakeSampler>(SamplerInitParams{});

        MtpExecutorComponents components;
        components.executor                 = std::move(executor);
        components.fake_target_model        = std::move(fake_target_model);
        components.fake_draft_model         = std::move(fake_draft_model);
        components.fake_draft_prefill_model = std::move(fake_draft_prefill_model);
        components.fake_fast_topk_sampler   = std::move(fake_fast_topk_sampler);
        components.fake_speculative_sampler = std::move(fake_speculative_sampler);
        components.fake_sampler             = std::move(fake_sampler);
        components.model_config             = model_config;
        components.runtime_config           = runtime_config;
        components.resource_context         = resource_context;

        return components;
    }

    void setupFakeModels(MtpExecutor*                            executor,
                         std::unique_ptr<FakeModel>              fake_target_model,
                         std::unique_ptr<FakeModel>              fake_draft_model,
                         std::unique_ptr<FakeFastTopKSampler>    fake_fast_topk_sampler,
                         std::unique_ptr<FakeSpeculativeSampler> fake_speculative_sampler,
                         std::unique_ptr<FakeSampler>            fake_sampler,
                         std::unique_ptr<FakeModel>              fake_draft_prefill_model = nullptr) {
        executor->setTargetModel(std::move(fake_target_model));
        executor->setDraftModel(std::move(fake_draft_model));
        if (fake_draft_prefill_model) {
            executor->setDraftPrefillModel(std::move(fake_draft_prefill_model));
        }
        executor->setFastTopKSampler(std::move(fake_fast_topk_sampler));
        executor->setSpeculativeSampler(std::move(fake_speculative_sampler));
        executor->setSampler(std::move(fake_sampler));
    }

    void setupFakeModelsWithRealSamplers(MtpExecutor*                              executor,
                                         std::unique_ptr<FakeModel>                fake_target_model,
                                         std::unique_ptr<FakeModel>                fake_draft_model,
                                         std::unique_ptr<spec::FastTopKSampler>    fast_topk_sampler,
                                         std::unique_ptr<spec::SpeculativeSampler> speculative_sampler,
                                         std::unique_ptr<Sampler>                  sampler,
                                         std::unique_ptr<FakeModel>                fake_draft_prefill_model = nullptr) {
        executor->setTargetModel(std::move(fake_target_model));
        executor->setDraftModel(std::move(fake_draft_model));
        if (fake_draft_prefill_model) {
            executor->setDraftPrefillModel(std::move(fake_draft_prefill_model));
        }
        executor->setFastTopKSampler(std::move(fast_topk_sampler));
        executor->setSpeculativeSampler(std::move(speculative_sampler));
        executor->setSampler(std::move(sampler));
    }

    void runTargetOnlyPrefillScenario(RoleType                   role_type,
                                      bool                       simulate_multi_dp,
                                      bool                       expect_draft_forward,
                                      bool                       simulate_cp_mutation    = false,
                                      std::optional<std::string> deferred_capture_error  = std::nullopt,
                                      SpeculativeType            sp_type                 = SP_TYPE_MTP,
                                      bool                       existing_stream_error   = false,
                                      bool                       enable_frontend_metrics = false) {
        MtpExecutorTestConfig test_config;
        test_config.role_type = role_type;
        test_config.sp_type   = sp_type;
        if (sp_type == SP_TYPE_DSPARK) {
            test_config.dspark_mask_token_id = 0;
        }
        auto components = createMtpExecutorComponents(test_config);
        if (simulate_multi_dp) {
            ASSERT_EQ(components.executor->parallelism_config_.tp_size, 1);
            components.executor->parallelism_config_.dp_size    = 2;
            components.executor->parallelism_config_.world_size = 2;
        }
        auto target_only_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
        target_only_stream->generateConfig()->frontend_metric_streaming = enable_frontend_metrics;
        const bool expect_frontend_samples = enable_frontend_metrics && isKmonMetricReportingEnabled();
        EXPECT_TRUE(target_only_stream->generateConfig()->isPrefillOnly());
        EXPECT_TRUE(target_only_stream->generateConfig()->reuse_cache);
        EXPECT_FALSE(target_only_stream->reuseCache());

        auto target_input                  = GptModelInputs{};
        target_input.combo_tokens          = torch::tensor({0, 1, 2, 3}, torch::kInt32);
        target_input.input_lengths         = torch::tensor({4}, torch::kInt32);
        target_input.prefix_lengths        = torch::tensor({0}, torch::kInt32);
        target_input.lm_output_indexes     = torch::tensor({3}, torch::kInt32);
        target_input.skip_lm_head          = true;
        target_input.capture_hidden_states = true;

        auto target_output = GptModelOutputs{};
        target_output.all_hidden_states =
            torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
        vector<string> forward_trace;
        components.fake_target_model->setInputs({target_input});
        components.fake_target_model->setOutputs({target_output});
        components.fake_target_model->setForwardTrace(&forward_trace, "target");
        if (existing_stream_error) {
            components.fake_target_model->setForwardObserver([target_only_stream, &forward_trace]() {
                target_only_stream->reportError(ErrorCode::INVALID_PARAMS, "existing request error");
                forward_trace.push_back("target.request_error_reported");
            });
        }
        auto* draft_forward_model =
            sp_type == SP_TYPE_DSPARK ? components.fake_draft_prefill_model.get() : components.fake_draft_model.get();
        draft_forward_model->setForwardTrace(&forward_trace, "draft");
        if (deferred_capture_error.has_value()) {
            components.fake_target_model->setDeferredHiddenStateCaptureError(*deferred_capture_error);
        }

        if (expect_draft_forward) {
            auto draft_input                  = GptModelInputs{};
            draft_input.combo_tokens          = sp_type == SP_TYPE_DSPARK ? torch::tensor({0, 1, 2, 3}, torch::kInt32) :
                                                                            torch::tensor({1, 2, 3, 0}, torch::kInt32);
            draft_input.input_lengths         = torch::tensor({4}, torch::kInt32);
            draft_input.prefix_lengths        = torch::tensor({0}, torch::kInt32);
            draft_input.lm_output_indexes     = torch::tensor({3}, torch::kInt32);
            draft_input.last_hidden_states    = target_output.all_hidden_states;
            draft_input.skip_lm_head          = true;
            draft_input.capture_hidden_states = false;
            draft_forward_model->setInputs({draft_input});
            draft_forward_model->setOutputs({GptModelOutputs{}});
        }

        auto* target_model        = components.fake_target_model.get();
        auto* draft_model         = draft_forward_model;
        auto* draft_sampler       = components.fake_fast_topk_sampler.get();
        auto* speculative_sampler = components.fake_speculative_sampler.get();
        auto* target_sampler      = components.fake_sampler.get();
        setupFakeModels(components.executor.get(),
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler),
                        std::move(components.fake_draft_prefill_model));

        auto status = components.executor->process(ScheduleOutput{{target_only_stream}});
        ASSERT_TRUE(status.ok());
        if (deferred_capture_error.has_value()) {
            EXPECT_TRUE(target_only_stream->hasError());
            auto output = target_only_stream->nextOutput();
            ASSERT_FALSE(output.ok());
            if (existing_stream_error) {
                EXPECT_EQ(output.status().code(), ErrorCode::INVALID_PARAMS);
                EXPECT_EQ(target_only_stream->stopReason(), "existing request error");
                EXPECT_NE(output.status().ToString().find("existing request error"), std::string::npos);
            } else {
                EXPECT_NE(output.status().ToString().find(*deferred_capture_error), std::string::npos);
            }
        } else {
            EXPECT_FALSE(target_only_stream->hasError());
            EXPECT_TRUE(target_only_stream->hasEvent(StreamEvents::GenerateDone));
            EXPECT_EQ(target_only_stream->getCompleteTokenIds()->completeTokenIdsVec(0), (vector<int>{0, 1, 2, 3}));
            EXPECT_EQ(target_only_stream->outputTokenLen(), 0);
            EXPECT_EQ(target_only_stream->getSPOutputBuffer(), nullptr);

            auto output = target_only_stream->nextOutput();
            ASSERT_TRUE(output.ok());
            ASSERT_EQ(output.value().generate_outputs.size(), 1);
            EXPECT_TRUE(output.value().generate_outputs[0].finished);
            EXPECT_EQ(output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
            if (expect_frontend_samples) {
                EXPECT_EQ(output.value().frontend_context_token_num, 4);
                EXPECT_EQ(output.value().frontend_context_token_num_with_cache, 4);
                ASSERT_TRUE(output.value().frontend_context_execute_time_us.has_value());
                EXPECT_GT(*output.value().frontend_context_execute_time_us, 0);
                EXPECT_EQ(output.value().frontend_context_execute_time_with_cache_us,
                          output.value().frontend_context_execute_time_us);
                EXPECT_EQ(target_only_stream->frontendContextTokenNum(), 4);
                EXPECT_EQ(target_only_stream->frontendContextExecuteTimeUs(),
                          *output.value().frontend_context_execute_time_us);
            } else {
                EXPECT_FALSE(output.value().frontend_context_token_num.has_value());
                EXPECT_FALSE(output.value().frontend_context_execute_time_us.has_value());
            }
            EXPECT_FALSE(target_only_stream->hasOutput());
        }

        vector<string> expected_forward_trace{"target"};
        if (existing_stream_error) {
            expected_forward_trace.push_back("target.request_error_reported");
        }
        if (expect_draft_forward) {
            expected_forward_trace.push_back("draft");
        }
        if (deferred_capture_error.has_value()) {
            expected_forward_trace.push_back("target.capture_error_taken");
        }
        EXPECT_EQ(forward_trace, expected_forward_trace);
        EXPECT_EQ(target_model->forwardCount(), 1);
        EXPECT_EQ(draft_model->forwardCount(), expect_draft_forward ? 1 : 0);
        EXPECT_EQ(draft_sampler->forwardCount(), 0);
        EXPECT_EQ(speculative_sampler->forwardCount(), 0);
        EXPECT_EQ(target_sampler->forwardCount(), 0);
    }

    void runSnapshotFaultScenario(const char* directory);
    void runSingleBatchPrefillScenario(bool                         simulate_cp_mutation,
                                       bool                         with_cp_hidden_buffers = true,
                                       const MtpExecutorTestConfig* config_override        = nullptr,
                                       MtpExecutorComponents*       out                    = nullptr);
    void runSingleBatchDecodeScenario(bool                         with_prefill_only,
                                      const MtpExecutorTestConfig* config_override   = nullptr,
                                      int64_t*                     out_kv_len_before = nullptr);
    void runMultiBatchDecodeScenario(int seed_mode, bool use_mtp_hidden_buffer = false);

    GptModelOutputs createRandomGptModelOutputs(size_t token_num, size_t vocab_size, size_t hidden_size) {
        auto output              = GptModelOutputs{};
        output.logits            = torch::rand({(int64_t)token_num, (int64_t)vocab_size}, torch::kFloat32);
        output.all_hidden_states = torch::rand({(int64_t)token_num, (int64_t)hidden_size}, torch::kFloat32);
        return output;
    }
};

#if USING_CUDA
TEST_F(MtpExecutorTest, LinearReplayGatherPreservesCancelledBatchRows) {
    auto linear      = test::makeLinearSpec("linear", 16, TYPE_FP16, 1, 1);
    auto full        = test::makeMhaSpec("full", 16, TYPE_FP16, 1, 1);
    auto config      = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, 16);
    config.layer_num = 2;
    config.fromGroupedSpecs(
        {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
    auto draft = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 16);
    config.mtp_sub_configs.push_back(config.mergeMTPModule(draft, 0, config.layer_num));
    config.finalizeBlockNums(16, RuntimeConfig{});
    const auto linear_group_id = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay       = LinearReplayPlan::create({linear_group_id}, 2, 4, {1, 1}, {1, 1}, false, TYPE_FP16, 1);

    MtpExecutorTestConfig test_config;
    test_config.num_layers                    = 2;
    test_config.gen_num_per_cycle             = 3;
    auto  components                          = createMtpExecutorComponents(test_config, &config);
    auto* executor                            = components.executor.get();
    components.resource_context.cache_manager = executor->cache_manager_;
    std::list<GenerateStreamPtr> batch;
    for (int i = 0; i < 2; ++i) {
        auto stream = createDecodeStream(
            components.model_config,
            components.runtime_config,
            components.resource_context,
            {0, 1},
            {torch::tensor({2}, torch::kInt32).reshape({1, 1}), 1, torch::tensor({3}, torch::kInt32)});
        stream->generate_status_->status = StreamState::RUNNING;
        ASSERT_TRUE(stream->initKVBlock().ok());
        ASSERT_TRUE(stream->streamCacheResource().incrKVBlock().ok());
        batch.push_back(stream);
    }
    StreamGroups streams(batch);
    const auto   cancelled = batch.front();
    const auto   active    = batch.back();
    cancelled->reportError(ErrorCode::CANCELLED, "cancel after batch rows are fixed");

    std::vector<int32_t> ids;
    for (const auto& group : config.groups()) {
        for (const auto& stream : batch) {
            ids.push_back(stream->streamCacheResource().kvCache().blocks(0, group.tag).at(0));
        }
    }
    const auto     cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    TensorHolder   holder;
    GptModelInputs input;
    input.kv_cache_group_tags      = config.groupTags();
    input.kv_cache_kernel_block_id = torch::tensor(ids, cuda_i32).reshape({2, 2, 1});
    std::vector<GenerateStream::LinearReplayRound> rounds;
    const auto                                     status =
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, input, holder, rounds);
    ASSERT_TRUE(status.ok()) << status;
    ASSERT_EQ(rounds.size(), 2);
    auto slots = input.linear_replay->slot_ids.cpu();
    EXPECT_EQ(slots[0].item<int32_t>(), rounds[0].lease->slot_id);
    EXPECT_EQ(slots[1].item<int32_t>(), rounds[1].lease->slot_id);
    EXPECT_NE(rounds[0].lease->slot_id, rounds[1].lease->slot_id);
    EXPECT_EQ(input.linear_replay->history_log_banks.count_nonzero().item<int64_t>(), 0);

    executor->publishLinearReplayWindows(streams, *input.linear_replay, rounds, torch::ones({2}, cuda_i32));
    EXPECT_EQ(cancelled->streamCacheResource().linear_replay_.window, nullptr);
    ASSERT_NE(active->streamCacheResource().linear_replay_.window, nullptr);
    EXPECT_EQ(active->streamCacheResource().linear_replay_.window->lease, rounds[1].lease);
    EXPECT_EQ(active->streamCacheResource().linear_replay_.window->produced_log_bank, 1);

    const auto                 previous_length = active->seqLength();
    const StreamSpecUpdateInfo update{
        torch::tensor({3}, torch::kInt32).reshape({1, 1}), 1, torch::tensor({3}, torch::kInt32)};
    cancelled->specUpdate(update);
    active->specUpdate(update);
    EXPECT_EQ(cancelled->seqLength(), previous_length);
    EXPECT_EQ(active->seqLength(), previous_length + 1);
    EXPECT_EQ(cancelled->statusInfo().code(), ErrorCode::CANCELLED);
}

TEST_F(MtpExecutorTest, LinearReplayAsyncDispatchPreservesAcceptedWindowAndPageTable) {
    auto linear      = test::makeLinearSpec("linear", 16, TYPE_FP16, 1, 1);
    auto full        = test::makeMhaSpec("full", 16, TYPE_FP16, 1, 1);
    auto config      = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, 16);
    config.layer_num = 2;
    config.fromGroupedSpecs(
        {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
    auto draft = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 16);
    config.mtp_sub_configs.push_back(config.mergeMTPModule(draft, 0, config.layer_num));
    config.finalizeBlockNums(16, RuntimeConfig{});
    const auto linear_group_id = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay       = LinearReplayPlan::create({linear_group_id}, 1, 4, {1, 1}, {1, 1}, false, TYPE_FP16, 1);

    MtpExecutorTestConfig test_config;
    test_config.num_layers                    = 2;
    test_config.gen_num_per_cycle             = 3;
    auto  components                          = createMtpExecutorComponents(test_config, &config);
    auto* executor                            = components.executor.get();
    components.resource_context.cache_manager = executor->cache_manager_;
    auto stream =
        createDecodeStream(components.model_config,
                           components.runtime_config,
                           components.resource_context,
                           {0, 1},
                           {torch::tensor({2}, torch::kInt32).reshape({1, 1}), 1, torch::tensor({3}, torch::kInt32)});
    stream->generate_status_->status = StreamState::RUNNING;
    stream->setIsContextStream(false);
    stream->setContextPositionIds(torch::tensor({0, 1}, torch::kInt32));
    ASSERT_TRUE(stream->initKVBlock().ok());
    ASSERT_TRUE(stream->streamCacheResource().incrKVBlock().ok());

    const auto           cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    std::vector<int32_t> ids;
    for (const auto& group : config.groups()) {
        ids.push_back(stream->streamCacheResource().kvCache().blocks(0, group.tag).at(0));
    }
    auto           table = torch::tensor(ids, cuda_i32).reshape({2, 1, 1});
    StreamGroups   streams({stream});
    TensorHolder   holder;
    GptModelInputs input;
    input.kv_cache_group_tags      = config.groupTags();
    input.kv_cache_kernel_block_id = table;
    std::vector<GenerateStream::LinearReplayRound> rounds;
    ASSERT_TRUE(
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, input, holder, rounds).ok());

    spec::SpeculativeSamplerOutput accepted;
    accepted.accept_len        = torch::tensor({3}, cuda_i32);
    accepted.accept_tokens     = torch::tensor({1, 2, 3, 0}, cuda_i32).reshape({1, 4});
    accepted.accept_len_cpu    = accepted.accept_len.to(torch::kCPU, true);
    accepted.accept_tokens_cpu = accepted.accept_tokens.to(torch::kCPU, true);
    accepted.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
    MergedOutput draft_output;
    draft_output.sampler_output.token_ids       = torch::tensor({3}, cuda_i32).reshape({1, 1});
    draft_output.sampler_output.all_probs       = torch::ones({1, 4}, table.options().dtype(torch::kFloat32));
    draft_output.model_output.all_hidden_states = torch::zeros({4, 2}, draft_output.sampler_output.all_probs.options());
    auto ready                                  = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
    ready->record(cuda_graph::graphGetCurrentStream());
    const auto  verify_positions = torch::arange(2, 6, cuda_i32);
    const char* stream_async     = std::getenv("RTP_LLM_STREAM_ASYNC");
    if (stream_async && std::string(stream_async) == "1") {
        ASSERT_TRUE(executor->useStreamAsync());
        ASSERT_TRUE(executor
                        ->dispatchDecodeOutput(streams,
                                               {stream},
                                               accepted,
                                               verify_positions,
                                               table,
                                               table,
                                               draft_output.model_output,
                                               draft_output.sampler_output,
                                               input.linear_replay,
                                               rounds,
                                               ready,
                                               ready,
                                               nullptr,
                                               {})
                        .ok());
    } else {
        ASSERT_TRUE(executor
                        ->dispatchDecodeAsync(streams,
                                              accepted,
                                              verify_positions,
                                              table,
                                              table,
                                              draft_output,
                                              input.linear_replay,
                                              rounds,
                                              ready,
                                              ready,
                                              {})
                        .ok());
    }

    EXPECT_FALSE(stream->getNextPositionIdsGpu().defined());
    auto next_round = stream->prepareLinearReplayRound();
    ASSERT_TRUE(next_round.ok());
    ASSERT_NE(next_round->previous_window, nullptr);
    EXPECT_NE(next_round->previous_window->accept_len_gpu.data_ptr(), accepted.accept_len.data_ptr());
    EXPECT_EQ(next_round->historyLogBank(), 1);
    const char* async_prepare = std::getenv("RTP_LLM_MTP_ASYNC_PREPARE");
    EXPECT_EQ(executor->useAsyncPrepare(), async_prepare != nullptr && std::string(async_prepare) == "1");
    if (executor->useAsyncPrepare()) {
        auto prepare_input               = input;
        prepare_input.combo_tokens       = torch::zeros({1}, cuda_i32);
        prepare_input.input_lengths      = torch::ones({1}, cuda_i32);
        prepare_input.prefix_lengths     = torch::full({1}, 2, cuda_i32);
        prepare_input.sequence_lengths   = torch::full({1}, 3, cuda_i32);
        prepare_input.combo_position_ids = torch::full({1}, 7, cuda_i32);
        const auto expected_replay       = *input.linear_replay;
        bool       saw_prepare           = false;
        auto*      target_model          = components.fake_target_model.get();
        components.fake_target_model->setInputObserver([&](const GptModelInputs& prepared) {
            saw_prepare = true;
            EXPECT_TRUE(prepared.is_target_verify);
            ASSERT_TRUE(prepared.linear_replay.has_value());
            const auto expected = expected_replay.tensors();
            const auto actual   = prepared.linear_replay->tensors();
            for (size_t i = 0; i < expected.size(); ++i)
                EXPECT_EQ(actual[i]->data_ptr(), expected[i]->data_ptr());
            EXPECT_EQ(prepared.kv_cache_kernel_block_id.data_ptr(), table.data_ptr());
            EXPECT_EQ(prepared.combo_tokens.numel(), 4);
        });
        executor->setTargetModel(std::move(components.fake_target_model));
        executor->launchTargetVerifyPrepareAsync(prepare_input, 1);
        prepare_input.linear_replay.reset();
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_TRUE(saw_prepare);
        EXPECT_EQ(prepare_input.combo_position_ids.item<int32_t>(), 7);
        target_model->setInputObserver({});
    }
    executor->spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(stream->seqLength(), 6);

    // Simulate the sampler and verify buffers being reused in the next round.
    accepted.accept_len.fill_(1);
    input.linear_replay->anchor_processed_lengths.fill_(99);
    input.linear_replay->active_block_ids.fill_(-1);
    GptModelInputs next_input;
    next_input.kv_cache_group_tags      = input.kv_cache_group_tags;
    next_input.kv_cache_kernel_block_id = table;
    std::vector<GenerateStream::LinearReplayRound> next_rounds;
    ASSERT_TRUE(
        executor->batch_stream_processor_->gatherLinearReplayInputs(streams, config, next_input, holder, next_rounds)
            .ok());
    EXPECT_EQ(next_input.linear_replay->prev_accept_lengths.cpu().item<int32_t>(), 3);
    EXPECT_EQ(next_input.linear_replay->history_log_banks.cpu().item<int32_t>(), 1);
    EXPECT_EQ(next_input.linear_replay->anchor_processed_lengths.cpu().item<int32_t>(), 5);
    EXPECT_EQ(next_input.linear_replay->state_read_block_ids.cpu()[linear_group_id][0].item<int32_t>(),
              ids.at(linear_group_id));

    if (executor->useDeviceInput()) {
        const auto state = stream->getMtpAsyncDeviceState();
        ASSERT_TRUE(GenerateStream::hasMtpCacheSnapshot(state));
        EXPECT_TRUE(torch::equal(state.next_kv_cache_block_id_gpu.cpu(), table.cpu()));
        EXPECT_TRUE(torch::equal(state.next_kv_cache_kernel_block_id_gpu.cpu(), table.cpu()));
    }
}

TEST_F(MtpExecutorTest, LinearReplayTargetAnchorUsesDeviceStateOrHostFallback) {
    for (const bool has_device_state : {true, false}) {
        SCOPED_TRACE(has_device_state);
        MtpExecutorTestConfig config;
        config.gen_num_per_cycle = 2;
        auto  components         = createMtpExecutorComponents(config);
        auto* executor           = components.executor.get();
        if (!executor->useAsyncPrepare() || (!executor->useStreamAsync() && !executor->useAsyncDeviceState())) {
            GTEST_SKIP() << "Run with the mtp_linear_replay_async_test environment";
        }
        const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        auto       stream   = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        auto sp_output    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_output->tokens = torch::tensor({has_device_state ? 99 : 37, 1}, torch::kInt32).reshape({1, 2});
        stream->setSPOutputBuffer(sp_output);
        if (has_device_state) {
            GenerateStream::MtpAsyncDeviceState state;
            state.accept_tokens_gpu = torch::tensor({11, 37, 41}, cuda_i32).reshape({1, 3});
            state.accept_len_gpu    = torch::tensor({2}, cuda_i32);
            stream->setMtpAsyncDeviceState(state);
        }

        GptModelInputs input;
        input.combo_tokens      = torch::ones({1}, cuda_i32);
        input.input_lengths     = torch::ones({1}, cuda_i32);
        input.sequence_lengths  = torch::full({1}, 3, cuda_i32);
        input.lm_output_indexes = torch::zeros({1}, cuda_i32);
        executor->setTargetModel(std::move(components.fake_target_model));

        auto output = createRandomGptModelOutputs(1, 4, 2);
        components.fake_draft_model->setSkipInputCheck(true);
        components.fake_draft_model->setOutputs({output});
        spec::FastTopKSamplerOutput sampled;
        sampled.token_ids = torch::tensor({2}, cuda_i32).reshape({1, 1});
        sampled.all_probs = torch::ones({1, 4}, cuda_i32.dtype(torch::kFloat32));
        components.fake_fast_topk_sampler->setInputs({output.logits});
        components.fake_fast_topk_sampler->setOutputs({sampled});
        executor->setDraftModel(std::move(components.fake_draft_model));
        executor->setFastTopKSampler(std::move(components.fake_fast_topk_sampler));

        executor->launchTargetVerifyPrepareAsync(input, 1);
        std::vector<torch::Tensor> probabilities;
        torch::Tensor              tokens;
        int64_t                    forward_us = 0;
        executor->draftModelDecode(input, StreamGroups({stream}), probabilities, tokens, forward_us);
        EXPECT_EQ(toVec<int32_t>(input.combo_tokens), (std::vector<int32_t>{37, 1, 2}));
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
}
#endif

class MtpCacheStrideTest: public MtpExecutorTest, public ::testing::WithParamInterface<int> {};

TEST_P(MtpCacheStrideTest, ForwardAndPrepareUseSingleGroupStrideOnly) {
    const bool multiple_groups  = GetParam() != 0;
    const bool draft_has_linear = GetParam() == 2;
    auto       make_config      = [](bool with_linear, uint32_t head_size, bool single_layer = false) {
        auto full   = test::makeMhaSpec("full", 4, TYPE_FP16, 1, head_size);
        auto config = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 8);
        if (with_linear) {
            config.layer_num = single_layer ? 1 : 2;
            config.fromGroupedSpecs({test::makeLinearSpec("linear", 4, TYPE_FP16, 1, 1), full},
                                               {{0}, {single_layer ? 0 : 1}},
                                               {CacheGroupType::LINEAR, CacheGroupType::FULL},
                                               {"linear", "full"});
        }
        auto groups = config.topology().groups();
        for (auto& group : groups) {
            if (group.tag == "full") {
                test::setGroupLayout(group, head_size * 16, head_size * 4);  // bytes/physical block/layer
            }
        }
        config.setTopology(std::move(groups), config.topology().layers());
        return config;
    };
    auto target = make_config(multiple_groups, 3);
    auto draft  = make_config(draft_has_linear, 1, true);
    target.mtp_sub_configs.push_back(target.mergeMTPModule(draft, 0, target.layer_num));
    target.finalizeBlockNums(8, RuntimeConfig{});
    if (multiple_groups && !draft_has_linear) {
        EXPECT_TRUE(target.mtp_sub_configs[0]->layerIdsForGroup("linear").empty());
        EXPECT_EQ(target.mtp_sub_configs[0]->groupNums(), 2);  // groups, including placeholder
    }

    auto         components         = createMtpExecutorComponents(MtpExecutorTestConfig{}, &target);
    auto*        executor           = components.executor.get();
    const size_t target_stride      = multiple_groups ? 0 : 48;
    const size_t target_scale       = multiple_groups ? 0 : 12;
    const size_t draft_stride       = multiple_groups ? 0 : 16;
    const size_t draft_scale        = multiple_groups ? 0 : 4;
    bool         saw_target_prepare = false;
    bool         saw_draft_prepare  = false;
    components.fake_target_model->setInputObserver([&](const GptModelInputs& inputs) {
        saw_target_prepare = true;
        EXPECT_EQ(inputs.kv_block_stride_bytes, target_stride);
        EXPECT_EQ(inputs.kv_scale_stride_bytes, target_scale);
    });
    components.fake_draft_prefill_model->setInputObserver([&](const GptModelInputs& inputs) {
        saw_draft_prepare = true;
        EXPECT_TRUE(inputs.is_draft_extend);
        EXPECT_FALSE(inputs.is_target_verify);
        EXPECT_FALSE(inputs.linear_replay.has_value());
        EXPECT_EQ(inputs.kv_block_stride_bytes, draft_stride);
        EXPECT_EQ(inputs.kv_scale_stride_bytes, draft_scale);
    });
    executor->setTargetModel(std::move(components.fake_target_model));
    executor->setDraftPrefillModel(std::move(components.fake_draft_prefill_model));

    const auto     cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.combo_tokens          = torch::zeros({1}, cuda_i32);
    input.input_lengths         = torch::ones({1}, cuda_i32);
    input.prefix_lengths        = torch::ones({1}, cuda_i32);
    input.sequence_lengths      = torch::full({1}, 2, cuda_i32);
    input.kv_block_stride_bytes = 999;
    input.kv_scale_stride_bytes = 777;
    if (executor->useAsyncPrepare()) {
        executor->launchTargetVerifyPrepareAsync(input, 1);
        executor->launchDraftPrefillPrepareAsync(input);
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        executor->draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_TRUE(saw_target_prepare);
        EXPECT_EQ(saw_draft_prepare,
                  executor->batch_stream_processor_->draftInputLayout() != mtp::DraftInputLayout::COMPACT);
        EXPECT_EQ(input.kv_block_stride_bytes, 999u);
        EXPECT_EQ(input.kv_scale_stride_bytes, 777u);
    }

    executor->broadcastPostRejectionInputs(input);
    EXPECT_EQ(input.kv_block_stride_bytes, draft_stride);
    EXPECT_EQ(input.kv_scale_stride_bytes, draft_scale);

    bool saw_proposal = false;
    components.fake_draft_model->setInputObserver([&](const GptModelInputs& inputs) {
        saw_proposal = true;
        EXPECT_EQ(inputs.kv_block_stride_bytes, draft_stride);
        EXPECT_EQ(inputs.kv_scale_stride_bytes, draft_scale);
    });
    components.fake_draft_model->setInputs({input});
    components.fake_draft_model->setOutputs({GptModelOutputs{}});
    executor->setDraftModel(std::move(components.fake_draft_model));
    input.kv_block_stride_bytes = 999;
    input.kv_scale_stride_bytes = 777;
    // A non-root proposal forwards inputs without entering root-only sampling.
    executor->tp_rank_ = 1;
    StreamGroups          streams(std::list<GenerateStreamPtr>{});
    mtp::DSparkRoundState round;
    SamplerOutput         output;
    int64_t               forward_us = 0;
    executor->runDSparkProposal(input, streams, round, output, forward_us);
    EXPECT_TRUE(saw_proposal);
}

INSTANTIATE_TEST_SUITE_P(CacheTopology, MtpCacheStrideTest, ::testing::Values(0, 1, 2));

TEST_F(MtpExecutorTest, MixedCacheSnapshotsPrepareTokensLengthsAndPositionsWithoutWaiting) {
    const char* previous = std::getenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
    struct EnvGuard {
        std::optional<std::string> previous;
        ~EnvGuard() {
            if (previous)
                setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", previous->c_str(), 1);
            else
                unsetenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
        }
    } env_guard{previous ? std::optional<std::string>(previous) : std::nullopt};
    setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1", 1);
    for (int width : {1, 3}) {
        SCOPED_TRACE(width);
        MtpExecutorTestConfig config;
        config.gen_num_per_cycle = width;
        auto components          = createMtpExecutorComponents(config);
        auto initial             = StreamSpecUpdateInfo{torch::tensor({{3}}, torch::kInt32),
                                            1,
                                            torch::tensor({2}, torch::kInt32),
                                            torch::ones({1, 2}),
                                            torch::ones({1, 4})};
        auto steady              = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1, 2}, initial);
        auto fresh = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {1, 2}, initial);
        const auto&                         cache = components.executor->cache_manager_->cacheConfig();
        GenerateStream::MtpAsyncDeviceState state;
        state.next_kv_cache_block_id_gpu =
            torch::ones({cache.groupNums(), 1, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        state.next_kv_cache_kernel_block_id_gpu = state.next_kv_cache_block_id_gpu.clone();
        state.accept_tokens_gpu                 = torch::tensor({{1, 3}}, torch::kInt32).cuda();
        state.accept_len_gpu                    = torch::tensor({2}, torch::kInt32).cuda();
        state.next_seq_len_gpu                  = torch::tensor({6}, torch::kInt32).cuda();
        state.propose_tokens_gpu                = torch::tensor({{1}}, torch::kInt32).cuda();
        state.last_hidden_states_gpu            = torch::ones({1, 2}).cuda();
        steady->setMtpAsyncDeviceState(std::move(state));
        steady->incPendingAsyncBookkeeping();
        struct PendingGuard {
            GenerateStreamPtr stream;
            ~PendingGuard() {
                stream->decPendingAsyncBookkeepingAndMaybeRelease();
            }
        } pending{steady};
        auto model_config                    = components.model_config;
        model_config.has_positional_encoding = true;
        SpeculativeExecutionConfig speculative;
        speculative.gen_num_per_cycle = width;
        MtpBatchStreamProcessor processor(
            model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, cache, speculative, false);
        TensorHolder holder;
        // There is no worker to finish this counter: an added fallback wait
        // would deadlock instead of consuming the immutable snapshot.
        components.executor->waitPreviousBookkeepingBeforeStreamPreparation({steady, fresh});
        ASSERT_TRUE(steady->hasPendingAsyncBookkeeping());
        ASSERT_TRUE(steady->hasMtpCacheSnapshot());
        auto input = processor.gatherDecodeModelInput(StreamGroups({steady, fresh}), holder);
        ASSERT_TRUE(input.ok());
        if (width == 1) {
            processor.prepareOneStepSpecDecodeModelInput(StreamGroups({steady, fresh}), *input, holder);
            EXPECT_EQ((std::vector<int>{3, 1, 3, 2}), toVec<int>(input->combo_tokens));
            EXPECT_EQ((std::vector<int>{5, 6, 2, 3}), toVec<int>(input->combo_position_ids));
        } else {
            processor.prepareDecodeDraftModelInput(StreamGroups({steady, fresh}), *input, holder);
            EXPECT_EQ((std::vector<int>{1, 2}), toVec<int>(input->combo_tokens));
            EXPECT_EQ((std::vector<int>{5, 2}), toVec<int>(input->combo_position_ids));
        }
        EXPECT_EQ((std::vector<int>{5, 2}), toVec<int>(input->prefix_lengths));
        EXPECT_TRUE(steady->hasPendingAsyncBookkeeping());
        fresh->incPendingAsyncBookkeeping();
        EXPECT_THROW(processor.expandTargetVerifyPositionIds(StreamGroups({fresh}), *input), std::runtime_error);
        fresh->decPendingAsyncBookkeepingAndMaybeRelease();
    }
}

TEST_F(MtpExecutorTest, testMtpConstructorRejectsMissingProposal) {
    EngineInitParams params;
    params.model_id                    = 0;
    params.sp_config.gen_num_per_cycle = 3;
    std::unique_ptr<ProposeModelEngineInitParams> proposal;

    for (const auto role : {RoleType::PREFILL, RoleType::DECODE, RoleType::PDFUSION}) {
        params.parallelism_config.role_type = role;
        params.pd_sep_config.role_type      = role;
        for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
            params.sp_config.type = type;
            for (const bool warm_up : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "role=" << static_cast<int>(role)
                                                  << " type=" << static_cast<int>(type) << " warm_up=" << warm_up);
                try {
                    MtpExecutor executor(params, proposal, nullptr, 1, warm_up);
                    FAIL() << "MtpExecutor without a proposer must fail construction";
                } catch (const std::exception& error) {
                    EXPECT_NE(std::string(error.what()).find("MtpExecutor requires local proposal parameters"),
                              std::string::npos)
                        << error.what();
                }
            }
        }
    }
}

// The recorder singleton is process-wide: constructing an MtpExecutor without
// enable_batch_record first would leave it Disabled for the whole binary, so
// this runs as a death test to own a fresh process (RecordingEngineTest pattern).
TEST_F(MtpExecutorTest, CtorPublishesSpMetadata) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-ctor-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record = true;
            test_config.gen_num_per_cycle   = 2;
            auto components                 = createMtpExecutorComponents(test_config);
            ExecutionRecorder::instance().close();
            bool        manifest_found = false;
            std::string manifest;
            for (const auto& entry : std::filesystem::directory_iterator(std::string(directory) + "/batch_record")) {
                if (entry.path().filename().string().rfind("owner-", 0) == 0) {
                    std::ifstream in(entry.path() / "manifest.json");
                    std::string   content((std::istreambuf_iterator<char>(in)), {});
                    if (content.find("\"scope\":\"mtp_executor\"") != std::string::npos) {
                        manifest_found = true;
                        manifest       = content;
                    }
                }
            }
            ASSERT_TRUE(manifest_found) << "no mtp_executor manifest under " << directory;
            for (const auto* field : {"cache_block_tokens", "cache_groups", "cache_config"}) {
                EXPECT_NE(manifest.find(std::string("\"") + field + "\":"), std::string::npos) << manifest;
            }
            EXPECT_NE(manifest.find("\"sp_type\":\"mtp\""), std::string::npos) << manifest;
            EXPECT_NE(manifest.find("\"propose_step\":2"), std::string::npos) << manifest;
            EXPECT_NE(manifest.find("\"is_dspark\":false"), std::string::npos) << manifest;
            EXPECT_NE(manifest.find("\"decode_filter_policy\":\"sp_verify_step_sampling\""), std::string::npos)
                << manifest;
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

// Snapshot-anomaly containment: a gather path that skips the CPU length
// snapshot must fail the recording only (warning + dropped record), never the
// serving step — mirroring NormalExecutor's try/catch contract. Runs as a
// death test for process-wide singleton isolation.
class SnapshotFaultProcessor: public MtpBatchStreamProcessor {
public:
    using MtpBatchStreamProcessor::MtpBatchStreamProcessor;
    absl::StatusOr<GptModelInputs>
    gatherModelInput(const StreamGroups& stream_groups, TensorHolder& host_holder, bool record_lengths) const override {
        (void)record_lengths;  // Drop the flag: simulate a snapshot-less gather.
        return NormalBatchStreamProcessor::gatherModelInput(stream_groups, host_holder, false);
    }
};

void MtpExecutorTest::runSnapshotFaultScenario(const char* directory) {
    setenv("LOG_PATH", directory, 1);
    MtpExecutorTestConfig test_config;
    test_config.enable_batch_record = true;
    auto components                 = createMtpExecutorComponents(test_config);
    // Minimal single-request prefill data, mirroring the batch scenario.
    GenerateStreamPtr stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});
    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);
    target_output.logits           = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({1, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    auto draft_input               = GptModelInputs{};
    auto draft_output              = GptModelOutputs{};
    draft_input.combo_tokens       = torch::tensor({1, 2, 3, 1}, torch::kInt32);
    draft_input.input_lengths      = torch::tensor({4}, torch::kInt32);
    draft_input.prefix_lengths     = torch::tensor({0}, torch::kInt32);
    draft_input.lm_output_indexes  = torch::tensor({3}, torch::kInt32);
    draft_input.last_hidden_states = target_output.all_hidden_states;
    draft_output.logits            = torch::tensor({0.5f, 0.6f, 0.7f, 0.8f}).reshape({1, 4});
    draft_output.all_hidden_states =
        torch::tensor({0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f}).reshape({4, 2});
    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});
    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({1, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});
    const auto topk_probs = torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4});
    const auto topk_ids   = torch::tensor({2}, torch::kInt32).reshape({1, 1});
    const auto fast_topk  = spec::FastTopKSamplerOutput{topk_probs, topk_ids};
    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({fast_topk});
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));
    components.executor->setBatchProcessor(
        std::make_unique<SnapshotFaultProcessor>(components.model_config,
                                                 PDSepConfig{},
                                                 ProfilingDebugLoggingConfig{},
                                                 components.resource_context.cache_manager->cacheConfig(),
                                                 SpeculativeExecutionConfig{},
                                                 false));
    bool step_ok = false;
    try {
        const auto status = components.executor->process(ScheduleOutput{{stream}});
        step_ok           = status.ok() && !stream->hasError();
    } catch (...) {}
    ExecutionRecorder::instance().close();
    if (!step_ok) {
        fprintf(stderr, "snapshot fault must not fail the serving step\n");
        _exit(1);
    }
    _exit(0);
}

TEST_F(MtpExecutorTest, SnapshotFaultDoesNotFailServingStep) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    char directory[]                        = "/tmp/rtp-mtp-record-fault-XXXXXX";
    ASSERT_NE(mkdtemp(directory), nullptr);
    ASSERT_EXIT(runSnapshotFaultScenario(directory), ::testing::ExitedWithCode(0), "");
}

TEST_F(MtpExecutorTest, testMtpConstructorRejectsZeroProposalWidth) {
    MtpExecutorTestConfig test_config;
    test_config.sp_type           = SP_TYPE_MTP;
    test_config.gen_num_per_cycle = 0;

    try {
        (void)createMtpExecutorComponents(test_config);
        FAIL() << "expected ordinary MTP construction to reject zero proposal width";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("proposal width/gen_num_per_cycle must be positive"), std::string::npos);
    }
}

void MtpExecutorTest::runSingleBatchPrefillScenario(bool                         simulate_cp_mutation,
                                                    bool                         with_cp_hidden_buffers,
                                                    const MtpExecutorTestConfig* config_override,
                                                    MtpExecutorComponents*       out) {
    MtpExecutorTestConfig test_config;
    if (config_override) {
        test_config = *config_override;
    }
    test_config.gen_num_per_cycle = 4;
    auto components               = createMtpExecutorComponents(test_config);
    if (simulate_cp_mutation) {
        components.executor->parallelism_config_.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    }
    int profile_starts   = 0;
    int profile_finishes = 0;
    components.executor->setModelForwardCallbacks([&]() { ++profile_starts; }, [&]() { ++profile_finishes; });
    ASSERT_TRUE(components.executor->process({}).ok());
    EXPECT_EQ(profile_starts, 0);
    EXPECT_EQ(profile_finishes, 0);

    size_t batch_size = 1;

    // Create context stream
    GenerateStreamPtr stream1 = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});
    if (simulate_cp_mutation) {
        stream1->generateConfig()->max_new_tokens = 8;
        components.fake_target_model->setPostForwardInputMutation(torch::tensor({0, 1}, torch::kInt32),
                                                                  torch::tensor({2}, torch::kInt32));
    }

    // set fake model outputs
    auto target_input  = GptModelInputs{};
    auto target_output = GptModelOutputs{};

    // set fake target model inputs
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);
    target_output.logits           = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({(int64_t)batch_size, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    // set fake draft model outputs
    auto draft_input               = GptModelInputs{};
    auto draft_output              = GptModelOutputs{};
    draft_input.combo_tokens       = torch::tensor({1, 2, 3, 1}, torch::kInt32);
    draft_input.input_lengths      = torch::tensor({4}, torch::kInt32);
    draft_input.prefix_lengths     = torch::tensor({0}, torch::kInt32);
    draft_input.lm_output_indexes  = torch::tensor({3}, torch::kInt32);
    draft_input.last_hidden_states = target_output.all_hidden_states;
    draft_output.logits            = torch::tensor({0.5f, 0.6f, 0.7f, 0.8f}).reshape({(int64_t)batch_size, 4});
    draft_output.all_hidden_states =
        torch::tensor({0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f}).reshape({4, 2});
    if (simulate_cp_mutation && with_cp_hidden_buffers) {
        // Global token geometry is restored, but hidden rows stay CP-local.
        draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 2);
        components.fake_target_model->setMtpTargetHiddenStates(draft_input.last_hidden_states);
        components.fake_draft_model->setMtpLastHiddenStates(draft_output.all_hidden_states.narrow(0, 3, 1).clone());
        draft_output.all_hidden_states = draft_output.all_hidden_states.narrow(0, 0, 2);
        EXPECT_TRUE(components.fake_target_model->hasMtpTargetHiddenBuffer());
        EXPECT_EQ(draft_input.last_hidden_states.size(0), 2);
        EXPECT_EQ(draft_output.all_hidden_states.size(0), 2);
    }
    if (!simulate_cp_mutation) {
        // Draft prefill uses the output's own row count. The public MTP hidden
        // tensor must replace the ordinary hidden states without requiring an
        // explicit row count from the caller.
        draft_output.mtp_target_hidden_states =
            torch::tensor({0.21f, 0.22f, 0.23f, 0.24f, 0.25f, 0.26f, 0.27f, 0.28f}).reshape({4, 2});
    }

    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});

    // set fake sampler outputs
    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({(int64_t)batch_size, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // set fake fast topk sampler outputs
    auto fast_topk_sampler_output =
        spec::FastTopKSamplerOutput{torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({(int64_t)batch_size, 4}),
                                    torch::tensor({2}, torch::kInt32).reshape({(int64_t)batch_size, 1})};
    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({fast_topk_sampler_output});

    auto* target_model        = components.fake_target_model.get();
    auto* draft_model         = components.fake_draft_model.get();
    auto* draft_sampler       = components.fake_fast_topk_sampler.get();
    auto* speculative_sampler = components.fake_speculative_sampler.get();
    auto* target_sampler      = components.fake_sampler.get();

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    if (simulate_cp_mutation && !with_cp_hidden_buffers) {
        EXPECT_FALSE(target_model->hasMtpTargetHiddenBuffer());
        try {
            (void)components.executor->process(ScheduleOutput{{stream1}});
            FAIL() << "expected CP prefill to reject a missing draft last-hidden buffer";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("CP MTP draft last-hidden buffer must contain per-request rows"),
                      std::string::npos);
        }
        if (out) {
            *out = std::move(components);
        }
        return;
    }

    // Verify executor was created successfully
    auto status = components.executor->process(ScheduleOutput{{stream1}});
    ASSERT_TRUE(status.ok());
    if (simulate_cp_mutation) {
        EXPECT_FALSE(stream1->hasError());
    }
    // PDFUSION runs prefill followed by an idle decode phase here: count one
    // real work step, with balanced callbacks, rather than both phases.
    EXPECT_EQ(profile_starts, 1);
    EXPECT_EQ(profile_finishes, 1);

    // check stream result
    checkOutput(stream1,
                {0, 1, 2, 3, 1},
                {1, 2},
                {0.0, 0.0, 1.0, 0.0},
                simulate_cp_mutation ? std::vector<float>{0.17, 0.18} : std::vector<float>{0.27, 0.28});
    if (simulate_cp_mutation) {
        EXPECT_EQ(target_model->forwardCount(), 1);
        EXPECT_EQ(draft_model->forwardCount(), 1);
        EXPECT_EQ(draft_sampler->forwardCount(), 1);
        EXPECT_EQ(speculative_sampler->forwardCount(), 0);
        EXPECT_EQ(target_sampler->forwardCount(), 1);
    }
    if (out) {
        *out = std::move(components);
    }
}

// Stop at the first draft forward: the regression concerns the real decodeStep
// caller's TP input construction, before proposal sampling or target execution.
struct TpProposalReached {};

TEST_F(MtpExecutorTest, DISABLED_BlockDraftTpReceiver) {
    const auto rank_env = std::getenv("RTP_MTP_PROPOSAL_TEST_RANK");
    const auto base_env = std::getenv("RTP_MTP_PROPOSAL_TEST_BASE");
    ASSERT_NE(rank_env, nullptr);
    ASSERT_NE(base_env, nullptr);
    ::alarm(90);
    const int rank        = std::atoi(rank_env);
    auto&     broadcaster = CpuTpBroadcaster::instance();
    broadcaster.initialize(rank, 2, base_env);
    auto cleanup = std::shared_ptr<void>(nullptr, [&](void*) {
        broadcaster.reset();
        ::alarm(0);
    });

    for (const auto sp_type : {SP_TYPE_DSPARK, SP_TYPE_DFLASH}) {
        SCOPED_TRACE(static_cast<int>(sp_type));
        if (rank == 0) {
            // A CPU-only wire peer exercises the real TP serializer without
            // requiring NCCL or a second GPU. The wire carries canonical rows,
            // and the receiver supplies their tags from its local topology.
            GptModelInputs input;
            const int      width           = sp_type == SP_TYPE_DFLASH ? 3 : 2;
            input.combo_tokens             = torch::zeros({width}, torch::kInt32);
            input.input_lengths            = torch::tensor({width}, torch::kInt32);
            input.prefix_lengths           = torch::tensor({4}, torch::kInt32);
            input.sequence_lengths         = torch::empty({0}, torch::kInt32);
            input.lm_output_indexes        = torch::arange(sp_type == SP_TYPE_DFLASH ? 1 : 0, width, torch::kInt32);
            input.kv_cache_group_tags      = {"full", "linear"};
            input.kv_cache_block_id        = torch::tensor({1, 2, 3, 4}, torch::kInt32).reshape({2, 1, 2});
            input.kv_cache_kernel_block_id = torch::tensor({5, 6, 7, 8, 9, 10}, torch::kInt32).reshape({2, 1, 3});
            input.kv_cache_group_types     = torch::tensor(
                {static_cast<int>(CacheGroupType::FULL), static_cast<int>(CacheGroupType::LINEAR)}, torch::kInt32);
            input.kv_cache_update_mapping = torch::tensor({1, 5, 6}, torch::kInt32).reshape({1, 3});
            input.is_target_verify        = true;
            ParallelismConfig parallelism;
            parallelism.tp_size = 2;
            parallelism.tp_rank = 0;
            tpSyncModelInputs(input, parallelism);
            continue;
        }

        auto full        = test::makeMhaSpec("full", 4, TYPE_FP16, 1, 2);
        auto target      = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 8);
        target.layer_num = 2;
        target.fromGroupedSpecs({test::makeLinearSpec("linear", 4, TYPE_FP16, 1, 1), full},
                                {{0}, {1}},
                                {CacheGroupType::LINEAR, CacheGroupType::FULL},
                                {"linear", "full"});
        auto draft = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 8);
        target.mtp_sub_configs.push_back(target.mergeMTPModule(draft, 0, target.layer_num));
        target.finalizeBlockNums(8, RuntimeConfig{});

        MtpExecutorTestConfig config;
        config.sp_type                        = sp_type;
        config.vocab_size_override            = config.vocab_size;
        config.gen_num_per_cycle              = 2;
        config.dspark_mask_token_id           = 0;
        config.role_type                      = sp_type == SP_TYPE_DFLASH ? RoleType::PDFUSION : RoleType::DECODE;
        auto  components                      = createMtpExecutorComponents(config, &target);
        auto* executor                        = components.executor.get();
        executor->tp_rank_                    = 1;
        executor->parallelism_config_.tp_rank = 1;
        executor->parallelism_config_.tp_size = 2;
        bool reached_proposal                 = false;
        components.fake_draft_model->setInputObserver([&](const GptModelInputs& input) {
            reached_proposal = true;
            EXPECT_EQ(input.kv_cache_group_tags, (std::vector<std::string>{"full", "linear"}));
            checkTensorEqual(input.kv_cache_block_id, torch::tensor({1, 2, 3, 4}, torch::kInt32).reshape({2, 1, 2}));
            checkTensorEqual(input.kv_cache_kernel_block_id,
                             torch::tensor({5, 6, 7, 8, 9, 10}, torch::kInt32).reshape({2, 1, 3}));
            checkTensorEqual(
                input.kv_cache_group_types,
                torch::tensor({static_cast<int>(CacheGroupType::FULL), static_cast<int>(CacheGroupType::LINEAR)},
                              torch::kInt32));
            checkTensorEqual(input.kv_cache_update_mapping, torch::tensor({1, 5, 6}, torch::kInt32).reshape({1, 3}));
            throw TpProposalReached{};
        });
        setupFakeModels(executor,
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler));
        MtpMetricsCollector metrics;
        // Real non-root ranks have no streams; metadata must come from their
        // local gather configuration and survive proposal-input construction.
        EXPECT_THROW(executor->decodeStep({}, metrics), TpProposalReached);
        EXPECT_TRUE(reached_proposal);
    }
}

TEST(MtpExecutorTpTest, BlockDraftProposalPreservesReceiverCacheIdentity) {
    const auto        tmpdir  = std::getenv("TMPDIR");
    std::string       pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/mtp_proposal.XXXXXX";
    std::vector<char> temp_path(pattern.begin(), pattern.end());
    temp_path.push_back('\0');
    ASSERT_NE(::mkdtemp(temp_path.data()), nullptr);
    const std::string  base = std::string(temp_path.data()) + "/b";
    std::vector<pid_t> children;
    auto               cleanup  = std::shared_ptr<void>(nullptr, [&](void*) {
        for (const auto pid : children) {
            if (pid > 0) {
                ::kill(pid, SIGKILL);
                while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
            }
        }
        ::unlink((base + "_0.sock").c_str());
        ::rmdir(temp_path.data());
    });
    const auto         deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<std::string> env_strings;
        for (char** entry = environ; *entry != nullptr; ++entry) {
            const std::string value(*entry);
            if (value.rfind("GTEST_", 0) != 0 && value.rfind("TEST_PREMATURE_EXIT_FILE=", 0) != 0
                && value.rfind("RTP_MTP_PROPOSAL_TEST_", 0) != 0 && value.rfind("RTP_LLM_DEVICE_INPUT", 0) != 0
                && value.rfind("RTP_LLM_MTP_ASYNC_PREPARE=", 0) != 0 && value.rfind("RTP_LLM_STREAM_ASYNC=", 0) != 0
                && value.rfind("RTP_LLM_MTP_ASYNC_DEVICE_STATE=", 0) != 0
                && value.rfind("RTP_LLM_DROP_BROAD_SYNC=", 0) != 0) {
                env_strings.push_back(value);
            }
        }
        env_strings.insert(env_strings.end(),
                           {"RTP_MTP_PROPOSAL_TEST_RANK=" + std::to_string(rank),
                            "RTP_MTP_PROPOSAL_TEST_BASE=" + base,
                            "RTP_LLM_DEVICE_INPUT=0",
                            "RTP_LLM_DEVICE_INPUT_CHECK=0",
                            "RTP_LLM_MTP_ASYNC_PREPARE=0",
                            "RTP_LLM_STREAM_ASYNC=0",
                            "RTP_LLM_MTP_ASYNC_DEVICE_STATE=0",
                            "RTP_LLM_DROP_BROAD_SYNC=0"});
        std::vector<char*> child_env;
        for (auto& value : env_strings) {
            child_env.push_back(value.data());
        }
        child_env.push_back(nullptr);
        // Re-exec avoids forking a CUDA runtime initialized by earlier tests.
        std::vector<std::string> args = {"/proc/self/exe",
                                         "--gtest_filter=MtpExecutorTest.DISABLED_BlockDraftTpReceiver",
                                         "--gtest_also_run_disabled_tests",
                                         "--gtest_output="};
        std::vector<char*>       child_args;
        for (auto& arg : args) {
            child_args.push_back(arg.data());
        }
        child_args.push_back(nullptr);
        pid_t     pid    = -1;
        const int result = ::posix_spawn(&pid, "/proc/self/exe", nullptr, nullptr, child_args.data(), child_env.data());
        ASSERT_EQ(result, 0);
        children.push_back(pid);
    }
    for (auto& pid : children) {
        int   status = 0;
        pid_t waited = 0;
        do {
            waited = ::waitpid(pid, &status, WNOHANG);
            if (waited == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        } while ((waited == 0 || (waited < 0 && errno == EINTR)) && std::chrono::steady_clock::now() < deadline);
        ASSERT_EQ(waited, pid) << "TP proposal child did not finish before the deadline";
        pid = -1;  // Reaped: the cleanup guard must not signal a reused PID.
        EXPECT_TRUE(WIFEXITED(status)) << "TP proposal child failed: " << status;
        if (WIFEXITED(status)) {
            EXPECT_EQ(WEXITSTATUS(status), 0);
        }
    }
}

TEST_F(MtpExecutorTest, DFlashInitializesWithoutMarkovWeights) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    EXPECT_TRUE(components.executor->is_block_draft_);
    EXPECT_TRUE(components.executor->is_dflash_);
    EXPECT_FALSE(components.executor->dspark_markov_w1_.defined());
    EXPECT_FALSE(components.executor->dspark_markov_w2_.defined());
    EXPECT_EQ(components.executor->fast_topk_sampler_, nullptr);
}

// Build SpeculativeSamplingParams for direct sampler tests the way production
// gatherSpeculativeSamplingParams does: one stochastic/generator row per stream.
static spec::SpeculativeSamplingParams makeSpecSamplingParams(const std::list<GenerateStreamPtr>& streams) {
    spec::SpeculativeSamplingParams params;
    params.do_sample    = torch::empty({(int64_t)streams.size()}, torch::TensorOptions().dtype(torch::kBool));
    params.force_accept = torch::zeros({(int64_t)streams.size()}, torch::kBool);
    for (const auto& stream : streams) {
        const size_t row                      = params.generators.size();
        params.do_sample.data_ptr<bool>()[row] = stream->generateConfig()->stochastic();
        params.generators.push_back(stream->getGenerator());
    }
    return params;
}

TEST_F(MtpExecutorTest, DFlashExecutorRoutesOneBlockForwardToPlainSampler) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.vocab_size_override   = config.vocab_size;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->top_p = 0.001f;
    StreamGroups streams({stream});

    GptModelInputs input;
    input.combo_tokens      = torch::tensor({1, 3, 3, 3, 3, 3, 3, 3}, torch::kInt32);
    input.input_lengths     = torch::tensor({8}, torch::kInt32);
    input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    input.lm_output_indexes = torch::arange(1, 8, torch::kInt32);
    GptModelOutputs model_output;
    model_output.logits =
        torch::tensor({0.0f, 1.0f, 2.0f, 3.0f}, torch::TensorOptions().device(torch::kCUDA)).repeat({7, 1});
    components.fake_draft_model->setInputs({input});
    components.fake_draft_model->setOutputs({model_output});
    auto* model = components.fake_draft_model.get();
    components.executor->setDraftModel(std::move(components.fake_draft_model));
    mtp::DSparkRoundState state;
    state.anchors = torch::tensor({1}, torch::kInt32);
    SamplerOutput draft;
    int64_t       forward_us = 0;
    components.executor->runDSparkProposal(input, streams, state, draft, forward_us);

    EXPECT_EQ(model->forward_count_, 1);
    EXPECT_TRUE(torch::equal(draft.token_ids.cpu(), torch::full({1, 7}, 3, torch::kInt32)));
    // Nucleus sampling is stochastic even when q has only one surviving token.
    // DSpARK's temperature-only/Markov path cannot satisfy this contract.
    ASSERT_FALSE(draft.token_ids_are_point_mass);
    EXPECT_TRUE(torch::equal(draft.all_probs.cpu(),
                             torch::tensor({0.0f, 0.0f, 0.0f, 1.0f}).reshape({1, 1, 4}).repeat({1, 7, 1})));
}

TEST_F(MtpExecutorTest, DFlashMixedSamplingAndPaddedVocabularyRejection) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto greedy =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto stochastic =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {2, 3});
    greedy->generateConfig()->do_sample       = false;
    stochastic->generateConfig()->top_k       = 2;
    stochastic->generateConfig()->top_p       = 0.9f;
    stochastic->generateConfig()->temperature = 0.8f;
    const std::list<GenerateStreamPtr> streams{greedy, stochastic};
    auto                               options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    // Artificial lm-head padding dominates the logits but must never be sampled.
    auto logits = torch::full({14, 128}, 1000.0f, options);
    logits.narrow(1, 0, 4).copy_(torch::tensor({0.0f, 1.0f, 2.0f, 3.0f}, options).expand({14, 4}));
    spec::SpeculativeSampler sampler({}, 7);
    auto                     draft = sampler.sampleDFlashDraft(logits, streams, 4);
    ASSERT_FALSE(draft.token_ids_are_point_mass);
    EXPECT_EQ(draft.token_ids.size(0), 2);
    EXPECT_EQ(draft.token_ids.size(1), 7);
    EXPECT_EQ(draft.token_ids.max().item<int32_t>(), 3);
    EXPECT_TRUE(torch::equal(draft.all_probs[0], torch::tensor({0.0f, 0.0f, 0.0f, 1.0f}, options).expand({7, 4})));
    EXPECT_TRUE(torch::allclose(
        draft.all_probs[1],
        spec::dflashDraftProbabilities(logits.narrow(0, 7, 7).narrow(1, 0, 4), *stochastic->generateConfig())));

    SamplerOutput target;
    target.all_probs = torch::zeros({2, 8, 128}, options);
    target.all_probs.narrow(1, 0, 7).narrow(2, 0, 4).copy_(draft.all_probs);
    target.all_probs.select(1, 7).select(1, 1).fill_(1.0f);
    auto target_tokens = torch::ones({2, 8}, options.dtype(torch::kInt32));
    target_tokens.narrow(1, 0, 7).copy_(draft.token_ids);
    target.token_ids = target_tokens.reshape({16, 1});
    // Equal p and q must accept every proposal, including mixed greedy rows.
    auto result = sampler.forward(makeSpecSamplingParams(streams), draft, target);
    EXPECT_TRUE(torch::equal(result.accept_len.cpu(), torch::tensor({8, 8}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(result.accept_tokens.cpu(), target_tokens.cpu()));

    stochastic->generateConfig()->do_sample = false;
    auto point_mass                         = sampler.sampleDFlashDraft(logits, streams, 4);
    EXPECT_TRUE(point_mass.token_ids_are_point_mass);
    EXPECT_FALSE(point_mass.all_probs.defined());
    EXPECT_TRUE(torch::equal(point_mass.token_ids.cpu(), torch::full({2, 7}, 3, torch::kInt32)));
}

TEST_F(MtpExecutorTest, DFlashSeededDraftSamplingIsReproducible) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto make_seeded_stream     = [&]() {
        auto query                          = std::make_shared<GenerateInput>();
        query->input_ids                    = torch::tensor({0, 1}, torch::kInt32);
        query->generate_config              = std::make_shared<GenerateConfig>();
        query->generate_config->random_seed = 913;
        return std::make_shared<NormalGenerateStream>(
            query, components.model_config, components.runtime_config, components.resource_context, nullptr);
    };
    auto                     first   = make_seeded_stream();
    auto                     second  = make_seeded_stream();
    auto                     options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     logits  = torch::tensor({0.0f, 0.3f, 0.6f, 0.9f}, options).expand({7, 4});
    spec::SpeculativeSampler sampler({}, 7);
    auto                     a = sampler.sampleDFlashDraft(logits, {first}, 4);
    auto                     b = sampler.sampleDFlashDraft(logits, {second}, 4);
    EXPECT_TRUE(torch::equal(a.token_ids, b.token_ids));
    EXPECT_TRUE(torch::equal(a.all_probs, b.all_probs));
}

TEST_F(MtpExecutorTest, DFlashPartialRejectionUsesTargetResidualWithPaddedVocabulary) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DFLASH;
    config.gen_num_per_cycle    = 7;
    config.dspark_mask_token_id = 3;
    auto components             = createMtpExecutorComponents(config);
    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    // Stochastic request with a nucleus containing one token. It must retain
    // dense q, then reject against a target assigning that token zero mass.
    stream->generateConfig()->top_p  = 0.001f;
    auto                     options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     logits  = torch::tensor({0.0f, 1.0f, 2.0f, 3.0f}, options).expand({7, 4});
    spec::SpeculativeSampler sampler({}, 7);
    auto                     draft = sampler.sampleDFlashDraft(logits, {stream}, 4);
    ASSERT_FALSE(draft.token_ids_are_point_mass);
    for (int64_t first_rejected : {0, 3, 6}) {
        SamplerOutput target;
        target.all_probs = torch::zeros({1, 8, 128}, options);
        target.all_probs.narrow(1, first_rejected, 8 - first_rejected).select(2, 0).fill_(1.0f);
        target.all_probs.narrow(1, 0, first_rejected).select(2, 3).fill_(1.0f);
        target.token_ids = torch::zeros({8, 1}, options.dtype(torch::kInt32));
        target.token_ids.narrow(0, 0, first_rejected).fill_(3);
        auto result = sampler.forward(makeSpecSamplingParams({stream}), draft, target);
        EXPECT_EQ(result.accept_len.cpu()[0].item<int32_t>(), first_rejected + 1);
        auto tokens = result.accept_tokens.cpu()[0];
        EXPECT_EQ(tokens[first_rejected].item<int32_t>(), 0);
        EXPECT_TRUE(torch::equal(tokens.narrow(0, 0, first_rejected), torch::full({first_rejected}, 3, torch::kInt32)));
    }
}

TEST_F(MtpExecutorTest, testSingleBatchPrefill) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/false);
}

// Phase-1 speculative recording: prefill batches only, request timing via the
// shared FIFO enqueue path (request_id itself is scheduler-side and asserted
// by RecordingEngineTest). Death test for singleton isolation.
TEST_F(MtpExecutorTest, PrefillStepRecordsBatch) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-prefill-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            const auto batch_config =
                std::string("alog.max_msg_len=0\nalog.logger.batch_schedule=INFO, batchScheduleAppender\n")
                + "inherit.batch_schedule=false\nalog.appender.batchScheduleAppender=FileAppender\n"
                  "alog.appender.batchScheduleAppender.fileName="
                + std::string(directory)
                + "/batch_schedule.log\n"
                  "alog.appender.batchScheduleAppender.layout=PatternLayout\n"
                  "alog.appender.batchScheduleAppender.layout.LogPattern=%%m\n"
                  "alog.appender.batchScheduleAppender.async_flush=true\n";
            alog::Configurator::configureLoggerFromString(batch_config.c_str());
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record = true;
            MtpExecutorComponents components;
            runSingleBatchPrefillScenario(false, true, &test_config, &components);
            // Empty alignment round must not record anything new.
            ASSERT_TRUE(components.executor->process({}).ok());
            // close() drains the recorder queue before flushing alog; flushing
            // alog alone cannot wait for records still queued in the recorder.
            ExecutionRecorder::instance().close();
            std::ifstream in(std::string(directory) + "/batch_schedule.log");
            ASSERT_TRUE(in.good());
            const std::string  batches((std::istreambuf_iterator<char>(in)), {});
            std::istringstream lines(batches);
            size_t             batch_count = 0;
            for (std::string line; std::getline(lines, line);) {
                if (!line.empty()) {
                    ++batch_count;
                }
            }
            EXPECT_EQ(batch_count, 1u) << "expected only the prefill batch; empty process() must not record: "
                                       << batches;
            EXPECT_NE(batches.find("\"phase\":\"prefill\""), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"input_len\":4"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"q_len\":4"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"kv_len\":0"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"ttft_us\":"), std::string::npos) << batches;
            EXPECT_EQ(batches.find("\"ttft_us\":null"), std::string::npos) << batches;
            {
                const auto key_pos = batches.find("\"step_duration_us\":");
                ASSERT_NE(key_pos, std::string::npos) << batches;
                ASSERT_GT(std::stoull(batches.substr(key_pos + strlen("\"step_duration_us\":"), 12)), 0u) << batches;
            }
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

// Phase-2 speculative recording: a decode step records one sp_verify row per
// request slot with the verify width as q_len, the pre-verify cached length as
// kv_len, and the accepted token count backfilled at dispatch (same timing
// pattern as ttft_us). Draft-forward composition stays invisible to replay.
TEST_F(MtpExecutorTest, DecodeStepRecordsVerifyRows) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-decode-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            const auto batch_config =
                std::string("alog.max_msg_len=0\nalog.logger.batch_schedule=INFO, batchScheduleAppender\n")
                + "inherit.batch_schedule=false\nalog.appender.batchScheduleAppender=FileAppender\n"
                  "alog.appender.batchScheduleAppender.fileName="
                + std::string(directory)
                + "/batch_schedule.log\n"
                  "alog.appender.batchScheduleAppender.layout=PatternLayout\n"
                  "alog.appender.batchScheduleAppender.layout.LogPattern=%%m\n"
                  "alog.appender.batchScheduleAppender.async_flush=true\n";
            alog::Configurator::configureLoggerFromString(batch_config.c_str());
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record = true;
            int64_t kv_len_before           = -1;
            runSingleBatchDecodeScenario(false, &test_config, &kv_len_before);
            ASSERT_GE(kv_len_before, 0);
            rtp_llm::Logger::getBatchScheduleLogger()->flush();
            ExecutionRecorder::instance().close();
            std::ifstream     in(std::string(directory) + "/batch_schedule.log");
            const std::string batches((std::istreambuf_iterator<char>(in)), {});
            EXPECT_NE(batches.find("\"phase\":\"sp_verify\""), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"q_len\":5"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"kv_len\":" + std::to_string(kv_len_before)), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"accept_len\":3"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"request_id\":\"r"), std::string::npos) << batches;
            EXPECT_NE(batches.find("\"ttft_us\":"), std::string::npos) << batches;
            EXPECT_EQ(batches.find("\"accept_len\":null"), std::string::npos) << batches;
            EXPECT_EQ(batches.find("\"kv_len\":null"), std::string::npos) << batches;
            {
                const auto key_pos = batches.find("\"step_duration_us\":");
                ASSERT_NE(key_pos, std::string::npos) << batches;
                ASSERT_GT(std::stoull(batches.substr(key_pos + strlen("\"step_duration_us\":"), 12)), 0u) << batches;
            }
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

// The Bresenham decode sampling gate applies to speculative verify steps with
// the same semantics as the normal engine: rate < 1 thins steps without
// spending credit on non-recordable (empty/warmup) rounds.
TEST_F(MtpExecutorTest, DecodeSampleRateThinsSpVerifyRecords) {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            char directory[] = "/tmp/rtp-mtp-record-sample-XXXXXX";
            ASSERT_NE(mkdtemp(directory), nullptr);
            setenv("LOG_PATH", directory, 1);
            const auto batch_config =
                std::string("alog.max_msg_len=0\nalog.logger.batch_schedule=INFO, batchScheduleAppender\n")
                + "inherit.batch_schedule=false\nalog.appender.batchScheduleAppender=FileAppender\n"
                  "alog.appender.batchScheduleAppender.fileName="
                + std::string(directory)
                + "/batch_schedule.log\n"
                  "alog.appender.batchScheduleAppender.layout=PatternLayout\n"
                  "alog.appender.batchScheduleAppender.layout.LogPattern=%%m\n"
                  "alog.appender.batchScheduleAppender.async_flush=true\n";
            alog::Configurator::configureLoggerFromString(batch_config.c_str());
            MtpExecutorTestConfig test_config;
            test_config.enable_batch_record       = true;
            test_config.record_decode_sample_rate = 0.5;
            // First decode step: credit 0.5 < 1.0 -> the step is skipped whole.
            runSingleBatchDecodeScenario(false, &test_config, nullptr);
            rtp_llm::Logger::getBatchScheduleLogger()->flush();
            ExecutionRecorder::instance().close();
            std::ifstream     in(std::string(directory) + "/batch_schedule.log");
            const std::string batches((std::istreambuf_iterator<char>(in)), {});
            EXPECT_EQ(batches.find("\"phase\":\"sp_verify\""), std::string::npos) << batches;
            _exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

TEST_F(MtpExecutorTest, testSingleBatchPrefillRestoresCpInputBeforeDraftShift) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/true);
}

TEST_F(MtpExecutorTest, testCpPrefillDoesNotFallBackWithoutHiddenBuffers) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/true, /*with_cp_hidden_buffers=*/false);
}

TEST_F(MtpExecutorTest, testTargetOnlyFrontendMetricsReachTerminalBeforeEarlyReturn) {
    ScopedMtpMetricsServing serving;
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false, false, std::nullopt, SP_TYPE_MTP, false, true);
}

TEST_F(MtpExecutorTest, testTargetOnlyFrontendMetricsReachTerminalAfterAlignment) {
    ScopedMtpMetricsServing serving;
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, false, std::nullopt, SP_TYPE_MTP, false, true);
}

TEST_F(MtpExecutorTest, testTargetOnlyFrontendMetricsAreSuppressedDuringWarmup) {
    ScopedMtpMetricsServing      serving;
    ScopedKmonMetricsSuppression warmup;
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false, false, std::nullopt, SP_TYPE_MTP, false, true);
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, false, std::nullopt, SP_TYPE_MTP, false, true);
}

TEST_F(MtpExecutorTest, testTargetOnlyRunsTargetPrefillWithoutDraftOrSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false);
}

TEST_F(MtpExecutorTest, testTargetOnlyRunsDraftPrefillForMultiDpAlignmentWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true);
}

TEST_F(MtpExecutorTest, testDeferredCaptureErrorDoesNotOverwriteExistingStreamError) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false, false, "injected capture failure", SP_TYPE_MTP, true);
}

TEST_F(MtpExecutorTest, testDeferredCaptureErrorCompletesMultiDpDraftAlignmentBeforeFailing) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, false, "injected capture failure");
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlySingleDpRunsCommitBeforeDispatch) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, true, false, std::nullopt, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkDeferredCaptureErrorSingleDpRunsCommitBeforeFailing) {
    runTargetOnlyPrefillScenario(
        RoleType::PREFILL, false, true, false, "injected dspark capture failure", SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlyMultiDpAlignmentRunsCommitDraftAfterTargetWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, true, false, std::nullopt, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkDeferredCaptureErrorCompletesMultiDpCommitAlignmentBeforeFailing) {
    runTargetOnlyPrefillScenario(
        RoleType::PREFILL, true, true, false, "injected dspark capture failure", SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testTargetOnlyEarlyReturnRequiresSingleDpReplica) {
    EXPECT_TRUE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(1));
    EXPECT_FALSE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(2));
}

TEST_F(MtpExecutorTest, testEmptyDecodeIsSkipped) {
    EXPECT_TRUE(MtpExecutor::shouldSkipEmptyDecode(true));
    EXPECT_FALSE(MtpExecutor::shouldSkipEmptyDecode(false));
}

TEST_F(MtpExecutorTest, testHiddenStateCapturePolicy) {
    const std::vector<int64_t> configured_layer_ids = {0, 2};

    EXPECT_EQ(selectHiddenStateCaptureLayerIds(
                  HiddenStateCaptureModelRole::TARGET, RoleType::PREFILL, false, configured_layer_ids),
              configured_layer_ids);
    EXPECT_EQ(selectHiddenStateCaptureLayerIds(
                  HiddenStateCaptureModelRole::TARGET, RoleType::PDFUSION, false, configured_layer_ids),
              configured_layer_ids);
    EXPECT_TRUE(selectHiddenStateCaptureLayerIds(
                    HiddenStateCaptureModelRole::TARGET, RoleType::DECODE, false, configured_layer_ids)
                    .empty());
    EXPECT_TRUE(selectHiddenStateCaptureLayerIds(
                    HiddenStateCaptureModelRole::TARGET, RoleType::PREFILL, true, configured_layer_ids)
                    .empty());
    EXPECT_TRUE(selectHiddenStateCaptureLayerIds(
                    HiddenStateCaptureModelRole::DRAFT, RoleType::PREFILL, false, configured_layer_ids)
                    .empty());
}

TEST_F(MtpExecutorTest, testTargetOnlyPrefillCollectsContextTokenAndTpsMetrics) {
    MtpExecutorTestConfig test_config;
    test_config.role_type = RoleType::PREFILL;
    auto components       = createMtpExecutorComponents(test_config);
    auto stream           = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);

    StreamGroups        stream_groups({stream});
    MtpMetricsCollector metrics_collector;
    components.executor->collectPrefillMetrics(
        stream_groups, metrics_collector, /*schedule_time_us=*/1, /*model_forward_us=*/123);

    const auto& executor_collector = metrics_collector.executor_collector;
    EXPECT_EQ(executor_collector.context_batch_size, 1);
    EXPECT_EQ(executor_collector.execute_token_size, 4);
    EXPECT_EQ(executor_collector.max_seq_len, 4);
    EXPECT_EQ(executor_collector.context_batch_size_when_has_context, 1);
    EXPECT_EQ(executor_collector.execute_token_size_when_has_context, 4);
    EXPECT_EQ(executor_collector.max_seq_len_when_has_context, 4);
    EXPECT_EQ(executor_collector.model_forward_us, 123);
    EXPECT_TRUE(metrics_collector.tps_collector.hasContextTPS());
    EXPECT_TRUE(metrics_collector.tps_collector.hasContextTPSWithCache());
    EXPECT_DOUBLE_EQ(metrics_collector.tps_collector.totalTPS(), 4.0);
}

TEST_F(MtpExecutorTest, testDpFakeDecodePreservesDecodeWorkContract) {
    constexpr int         propose_step = 4;
    MtpExecutorTestConfig test_config;
    test_config.role_type         = RoleType::DECODE;
    test_config.gen_num_per_cycle = propose_step;
    auto components               = createMtpExecutorComponents(test_config);
    auto fake_decode_stream       = MtpExecutor::createMinFakeDecodeStream(propose_step,
                                                                     components.model_config,
                                                                     components.runtime_config,
                                                                     components.resource_context,
                                                                     components.model_config.vocab_size);

    // NormalEngine uses this stream when a DP decode rank is idle. It must remain decode work so the rank enters
    // the same model collective sequence; skipping it requires a separate cross-rank collective-safety proof.
    ASSERT_NE(fake_decode_stream, nullptr);
    EXPECT_TRUE(fake_decode_stream->isFakeStream());
    EXPECT_FALSE(fake_decode_stream->isContextStream());
    EXPECT_FALSE(fake_decode_stream->generateConfig()->isPrefillOnly());
    ASSERT_NE(fake_decode_stream->getSPOutputBuffer(), nullptr);
    EXPECT_EQ(fake_decode_stream->getSPOutputBuffer()->propose_step, propose_step);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit("fake block tables must not be prepared");
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reductions                                                = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&](bool ok) {
        ++reductions;
        return ok;
    };
    auto accept_len = torch::tensor({propose_step + 1}, torch::kInt32).to(torch::kCUDA);
    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1, /*is_fake_stream=*/true);
    ASSERT_TRUE(status.ok());
    EXPECT_FALSE(target_model->preparedAcceptLen().defined());
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
    EXPECT_EQ(reductions, 1u);
}

TEST_F(MtpExecutorTest, testDecodeRoleRejectsPrefillOnlyWithoutModelWork) {
    MtpExecutorTestConfig test_config;
    test_config.role_type = RoleType::DECODE;
    auto components       = createMtpExecutorComponents(test_config);

    auto stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
    EXPECT_TRUE(stream->generateConfig()->isPrefillOnly());
    EXPECT_TRUE(stream->generateConfig()->reuse_cache);
    EXPECT_FALSE(stream->reuseCache());

    auto* target_model   = components.fake_target_model.get();
    auto* draft_model    = components.fake_draft_model.get();
    auto* target_sampler = components.fake_sampler.get();
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok());
    ASSERT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(stream->stopReason(), kDecodeRolePrefillOnlyError);

    auto output = stream->nextOutput();
    ASSERT_FALSE(output.ok());
    EXPECT_EQ(output.status().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(target_model->forwardCount(), 0);
    EXPECT_EQ(draft_model->forwardCount(), 0);
    EXPECT_EQ(target_sampler->forwardCount(), 0);
}

TEST_F(MtpExecutorTest, testPrepareStreamsRejectsMixedPrefillExecutionBatchPerRequest) {
    MtpExecutorTestConfig test_config;
    test_config.role_type = RoleType::PDFUSION;
    auto components       = createMtpExecutorComponents(test_config);

    for (bool generation_first : {false, true}) {
        SCOPED_TRACE(generation_first ? "generation-first" : "prefill-first");
        auto prefill_only = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, 0);
        auto generation = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {2, 3}, 1);
        auto streams = generation_first ? std::list<GenerateStreamPtr>{generation, prefill_only} :
                                          std::list<GenerateStreamPtr>{prefill_only, generation};

        std::list<GenerateStreamPtr> prefill_streams;
        std::list<GenerateStreamPtr> decode_streams;
        components.executor->prepareStreams(streams, prefill_streams, decode_streams);

        EXPECT_TRUE(prefill_streams.empty());
        EXPECT_TRUE(decode_streams.empty());
        for (const auto& stream : {prefill_only, generation}) {
            EXPECT_TRUE(stream->hasError());
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(stream->stopReason(), kMixedExecutionModeBatchError);
        }
    }
}

TEST_F(MtpExecutorTest, testCPChunkedPrefillRestoresGlobalPositionIds) {
    // Use the real CP splitter with fake model forwards and TP collectives.
    for (const bool explicit_position_ids : {false, true}) {
        for (const bool middle_chunk : {false, true}) {
            SCOPED_TRACE(testing::Message()
                         << "explicit_position_ids=" << explicit_position_ids << ", middle_chunk=" << middle_chunk);
            MtpExecutorTestConfig test_config;
            test_config.gen_num_per_cycle                         = 2;
            test_config.mm_position_ids_style                     = explicit_position_ids ? MROPE : DEFAULT;
            test_config.position_id_len_factor                    = explicit_position_ids ? 3 : 1;
            auto  components                                      = createMtpExecutorComponents(test_config);
            auto& executor                                        = *components.executor;
            executor.parallelism_config_.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
            executor.warm_up_ = true;  // Stop after draft forward, before draft sampling.

            constexpr int prefix_len = 4;
            constexpr int chunk_len  = 8;
            const int     prompt_len = prefix_len + chunk_len + (middle_chunk ? 2 : 0);
            vector<int>   prompt{0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1};
            prompt.resize(prompt_len);
            auto stream = createContextStream(
                components.model_config, components.runtime_config, components.resource_context, prompt);
            stream->setReuseLength(prefix_len);
            stream->setChunkSize(chunk_len);
            stream->enableWarmupChunkWindow();
            ASSERT_EQ(stream->isMiddleChunk(), middle_chunk);

            torch::Tensor prompt_positions;
            if (explicit_position_ids) {
                prompt_positions =
                    (torch::arange(prompt_len, torch::kInt32).unsqueeze(1) * 10 + torch::arange(3, torch::kInt32))
                        .flatten();
                stream->setContextPositionIds(prompt_positions);
            }

            GptModelInputs target_input;
            target_input.combo_tokens      = torch::tensor({0, 1, 2, 3, 0, 1, 2, 3}, torch::kInt32);
            target_input.input_lengths     = torch::tensor({chunk_len}, torch::kInt32);
            target_input.prefix_lengths    = torch::tensor({prefix_len}, torch::kInt32);
            target_input.lm_output_indexes = torch::tensor({chunk_len - 1}, torch::kInt32);
            if (explicit_position_ids) {
                target_input.combo_position_ids = prompt_positions.narrow(0, prefix_len * 3, chunk_len * 3);
            }
            GptModelOutputs target_output;
            target_output.logits            = torch::zeros({1, 4});
            target_output.all_hidden_states = torch::zeros({chunk_len / 2, 2});
            components.fake_target_model->setInputs({target_input});
            components.fake_target_model->setOutputs({target_output});
            components.fake_target_model->forward_hook = [explicit_position_ids](GptModelInputs& input) {
                ParallelismConfig cp_config;
                cp_config.tp_size = 2;
                cp_config.tp_rank = 0;
                torch_ext::PyContextParallelParams cp_params;
                ZigZagProcessor(cp_config).handleInputs(input, cp_params);
                const int factor = explicit_position_ids ? 3 : 1;
                EXPECT_EQ(input.combo_tokens.numel(), chunk_len / 2);
                EXPECT_EQ(input.combo_position_ids.numel(), chunk_len / 2 * factor);
                // Preserve the real rank-local shape, but give the old buggy
                // memmove enough backing storage to fail assertions safely.
                auto storage         = torch::full({chunk_len * factor}, -999, input.combo_position_ids.options());
                auto local_positions = storage.narrow(0, 0, input.combo_position_ids.numel());
                local_positions.copy_(input.combo_position_ids);
                input.combo_position_ids = local_positions;
            };

            GptModelInputs draft_input     = target_input;
            draft_input.combo_tokens       = torch::tensor({1, 2, 3, 0, 1, 2, 3, middle_chunk ? 0 : 2}, torch::kInt32);
            draft_input.last_hidden_states = target_output.all_hidden_states;
            if (explicit_position_ids) {
                auto tail = middle_chunk ? torch::tensor({120, 121, 122}, torch::kInt32) :
                                           torch::tensor({112, 112, 112}, torch::kInt32);
                draft_input.combo_position_ids =
                    torch::cat({prompt_positions.narrow(0, (prefix_len + 1) * 3, (chunk_len - 1) * 3), tail});
            }
            components.fake_draft_model->setInputs({draft_input});
            components.fake_draft_model->setOutputs({GptModelOutputs{}});
            components.fake_sampler->setInputs({SamplerInputs{target_output.logits}});
            components.fake_sampler->setOutputs({SamplerOutput{torch::tensor({{2}}, torch::kInt32)}});
            executor.setTargetModel(std::move(components.fake_target_model));
            executor.setDraftModel(std::move(components.fake_draft_model));
            executor.setSampler(std::move(components.fake_sampler));
            MtpMetricsCollector metrics;
            EXPECT_TRUE(executor.prefillStep({stream}, metrics, 0).ok());
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkPrefillCommitDoesNotUseTargetVerifyContract) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::PREFILL;
    auto components                  = createMtpExecutorComponents(test_config);

    GenerateStreamPtr stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);

    GptModelOutputs target_output;
    target_output.logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({1, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    GptModelInputs commit_input     = target_input;
    commit_input.last_hidden_states = target_output.all_hidden_states;
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({GptModelOutputs{}});
    components.fake_draft_prefill_model->expectTargetVerify(false);

    auto publication_events = std::make_shared<std::vector<std::string>>();
    components.fake_target_model->setEventLog(publication_events, "target");
    components.fake_draft_prefill_model->setEventLog(publication_events, "draft");
    auto assert_not_dispatched = [stream]() {
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    };
    components.fake_target_model->setPublicationObserver(assert_not_dispatched);
    components.fake_draft_prefill_model->setPublicationObserver(assert_not_dispatched);

    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({1, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ((std::vector<std::string>{
                  "target.forward", "draft.forward", "target.wait_publication", "draft.wait_publication"}),
              *publication_events);
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 1}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    EXPECT_TRUE(stream->getProposeToken().empty());
}

namespace {

enum class PublicationOutcome {
    Success,
    Error,
    Exception
};

struct PublicationCase {
    const char*        name;
    int                tp_size;
    PublicationOutcome target;
    PublicationOutcome draft;
    bool               peer_ok;
};

/** Exercise the real TP publication reduction while scripting the collective's peer result. */
class PublicationCollectives {
public:
    explicit PublicationCollectives(std::function<bool(bool)> reduce) {
        ops_ = py::module_::import("types").attr("ModuleType")("mtp_publication_test").cast<py::module_>();
        registerExecCtxOps(ops_);
        ops_.attr("register_comm_ops")(
            py::cpp_function([](const std::vector<torch::Tensor>&, int64_t root, int mode) {
                EXPECT_EQ(root, 0);
                EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
            }),
            py::cpp_function([reduce](torch::Tensor status, int op, int mode, py::object dest) {
                EXPECT_EQ(op, static_cast<int>(ReduceOp::Min));
                EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                EXPECT_TRUE(dest.is_none());
                return torch::full_like(status, reduce(status.item<int32_t>() != 0));
            }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected allgather"; }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected isend"; }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected irecv"; }));
    }

    ~PublicationCollectives() {
        ops_.attr("clear_comm_ops")();
    }

private:
    py::module_ ops_;
};

}  // namespace

class EmbeddedPythonRuntime {
public:
    static void ensureInitialized() {
        if (!Py_IsInitialized()) {
            interpreter() = std::make_unique<py::scoped_interpreter>();
            registerShutdownListener();
            /** Resolve Python OpenSSL modules before the executable's linked BoringSSL symbols. */
            py::exec(R"(
import os
import sys
flags = sys.getdlopenflags()
try:
    sys.setdlopenflags(flags | os.RTLD_DEEPBIND)
    import hashlib
    import ssl
finally:
    sys.setdlopenflags(flags)
)");
            py::module_::import("torch");
        }
    }

private:
    class ShutdownListener: public ::testing::EmptyTestEventListener {
    public:
        void OnTestProgramEnd(const ::testing::UnitTest&) override {
            EmbeddedPythonRuntime::interpreter().reset();
        }
    };

    static std::unique_ptr<py::scoped_interpreter>& interpreter() {
        static std::unique_ptr<py::scoped_interpreter> instance;
        return instance;
    }

    static void registerShutdownListener() {
        static bool registered = false;
        if (!registered) {
            registered = true;
            ::testing::UnitTest::GetInstance()->listeners().Append(new ShutdownListener());
        }
    }
};

class MtpExecutorPublicationTest: public MtpExecutorTest, public ::testing::WithParamInterface<PublicationCase> {
public:
    static void SetUpTestSuite() {
        EmbeddedPythonRuntime::ensureInitialized();
    }
};

TEST_P(MtpExecutorPublicationTest, DispatchesOnlyAfterAllRanksPublishBothModels) {
    const auto& publication = GetParam();
    const bool  local_ok =
        publication.target == PublicationOutcome::Success && publication.draft == PublicationOutcome::Success;
    const bool            success = local_ok && publication.peer_ok;
    MtpExecutorTestConfig test_config;
    test_config.tp_size              = publication.tp_size;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::PREFILL;
    auto components                  = createMtpExecutorComponents(test_config);

    GenerateStreamPtr stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);

    GptModelOutputs target_output;
    target_output.logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({1, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f}).reshape({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    int  target_waits          = 0;
    int  draft_waits           = 0;
    int  reductions            = 0;
    auto assert_not_dispatched = [&] {
        EXPECT_FALSE(stream->hasError());
        EXPECT_TRUE(stream->isContextStream());
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    };
    auto configure_publication = [&](FakeModel& model, PublicationOutcome outcome, int& waits) {
        model.setPublicationObserver([&, counter = &waits] {
            ++*counter;
            assert_not_dispatched();
        });
        if (outcome == PublicationOutcome::Error) {
            model.setPublicationResult("store publication failed");
        } else if (outcome == PublicationOutcome::Exception) {
            model.setPublicationException(std::make_exception_ptr(std::runtime_error("store wait threw")));
        }
    };
    configure_publication(*components.fake_target_model, publication.target, target_waits);
    configure_publication(*components.fake_draft_prefill_model, publication.draft, draft_waits);
    PublicationCollectives collectives([&](bool reported_local_ok) {
        ++reductions;
        EXPECT_EQ(target_waits, 1);
        EXPECT_EQ(draft_waits, 1);
        EXPECT_EQ(reported_local_ok, local_ok);
        assert_not_dispatched();
        return reported_local_ok && publication.peer_ok;
    });

    GptModelInputs commit_input     = target_input;
    commit_input.last_hidden_states = target_output.all_hidden_states;
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({GptModelOutputs{}});
    components.fake_draft_prefill_model->expectTargetVerify(false);

    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({1, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    auto* target_model  = components.fake_target_model.get();
    auto* draft_prefill = components.fake_draft_prefill_model.get();
    auto* draft_model   = components.fake_draft_model.get();
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(target_model->forwardCount(), 1u);
    EXPECT_EQ(draft_prefill->forwardCount(), 1u);
    EXPECT_EQ(draft_model->forwardCount(), 0u);
    EXPECT_EQ(target_waits, 1);
    EXPECT_EQ(draft_waits, 1);
    EXPECT_EQ(reductions, publication.tp_size > 1 ? 1 : 0);
    EXPECT_EQ(stream->hasError(), !success);
    /** specUpdate clears context before checking errors, so unchanged tokens alone cannot exclude dispatch. */
    EXPECT_EQ(stream->isContextStream(), !success);
    if (success) {
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 1}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    } else {
        EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CACHE_STORE_STORE_FAILED);
        EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    }
    EXPECT_TRUE(stream->getProposeToken().empty());
}

INSTANTIATE_TEST_SUITE_P(
    DSpark,
    MtpExecutorPublicationTest,
    ::testing::Values(
        PublicationCase{"SingleRankSuccess", 1, PublicationOutcome::Success, PublicationOutcome::Success, true},
        PublicationCase{"SingleRankBothFail", 1, PublicationOutcome::Exception, PublicationOutcome::Error, true},
        PublicationCase{"AllRanksSuccess", 2, PublicationOutcome::Success, PublicationOutcome::Success, true},
        PublicationCase{"PeerOnlyFailure", 2, PublicationOutcome::Success, PublicationOutcome::Success, false},
        PublicationCase{"TargetError", 2, PublicationOutcome::Error, PublicationOutcome::Success, true},
        PublicationCase{"DraftError", 2, PublicationOutcome::Success, PublicationOutcome::Error, true},
        PublicationCase{"TargetException", 2, PublicationOutcome::Exception, PublicationOutcome::Success, true},
        PublicationCase{"DraftException", 2, PublicationOutcome::Success, PublicationOutcome::Exception, true},
        PublicationCase{"BothFail", 2, PublicationOutcome::Exception, PublicationOutcome::Error, true}),
    [](const ::testing::TestParamInfo<PublicationCase>& info) { return info.param.name; });

TEST_F(MtpExecutorTest, testMultiBatchPrefill) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 4;
    auto components               = createMtpExecutorComponents(test_config);

    size_t batch_size = 2;

    // Create context stream
    GenerateStreamPtr stream1 = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});
    GenerateStreamPtr stream2 =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {2, 3});

    // set fake model outputs
    auto target_input  = GptModelInputs{};
    auto target_output = GptModelOutputs{};

    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4, 2}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0, 0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3, 5}, torch::kInt32);
    target_output.logits =
        torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 1.1f, 1.2f, 1.3f, 1.4f}).reshape({(int64_t)batch_size, 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f, 1.01f, 1.02f, 1.03f, 1.04f})
            .reshape({6, 2});

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    // set fake draft model inputs
    auto draft_input  = GptModelInputs{};
    auto draft_output = GptModelOutputs{};

    draft_input.combo_tokens       = torch::tensor({1, 2, 3, 1, 3, 0}, torch::kInt32);
    draft_input.input_lengths      = torch::tensor({4, 2}, torch::kInt32);
    draft_input.prefix_lengths     = torch::tensor({0, 0}, torch::kInt32);
    draft_input.lm_output_indexes  = torch::tensor({3, 5}, torch::kInt32);
    draft_input.last_hidden_states = target_output.all_hidden_states;
    draft_output.logits =
        torch::tensor({0.5f, 0.6f, 0.7f, 0.8f, 1.5f, 1.6f, 1.7f, 1.8f}).reshape({(int64_t)batch_size, 4});
    draft_output.all_hidden_states =
        torch::tensor({0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f, 1.11f, 1.12f, 1.13f, 1.14f})
            .reshape({6, 2});

    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});

    // set fake sampler outputs
    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1, 0}, torch::kInt32).reshape({(int64_t)batch_size, 1})};

    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // set fake fast topk sampler inputs
    auto fast_topk_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({(int64_t)batch_size, 4}),
        torch::tensor({2, 1}, torch::kInt32).reshape({(int64_t)batch_size, 1})};

    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({fast_topk_sampler_output});

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    // Verify executor was created successfully
    auto status = components.executor->process(ScheduleOutput{{stream1, stream2}});
    ASSERT_TRUE(status.ok());

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {0.17, 0.18});
    checkOutput(stream2, {2, 3, 0}, {0, 1}, {0.0, 0.0, 1.0, 0.0}, {1.13, 1.14});
}

void MtpExecutorTest::runSingleBatchDecodeScenario(bool                         with_prefill_only,
                                                   const MtpExecutorTestConfig* config_override,
                                                   int64_t*                     out_kv_len_before) {
    // test single batch decode accept partial
    // input [0, 1, 2] + [3]
    // darft [3] + [2, 1, 3]
    // verify [3, 2, 0, 0, 0]
    // accept [3, 2, 0]
    // next draft [1]
    size_t propose_step = 4;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = 4;
    if (config_override) {
        test_config.enable_batch_record       = config_override->enable_batch_record;
        test_config.record_decode_sample_rate = config_override->record_decode_sample_rate;
    }
    auto components = createMtpExecutorComponents(test_config);

    size_t batch_size = 1;

    auto stream1_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto stream1_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto stream1_draft_token_probs = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}});

    StreamSpecUpdateInfo spec_update_info1{
        stream1_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream1_hidden_states, stream1_draft_token_probs};

    GenerateStreamPtr stream1 = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info1);
    GenerateStreamPtr prefill_only_stream;
    if (with_prefill_only) {
        prefill_only_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
        EXPECT_TRUE(prefill_only_stream->generateConfig()->isPrefillOnly());
        EXPECT_TRUE(prefill_only_stream->generateConfig()->reuse_cache);
        EXPECT_FALSE(prefill_only_stream->reuseCache());
    }

    // set fake prefill-only model inputs
    auto prefill_only_input = GptModelInputs{};
    if (with_prefill_only) {
        prefill_only_input.combo_tokens          = torch::tensor({0, 1, 2, 3}, torch::kInt32);
        prefill_only_input.input_lengths         = torch::tensor({4}, torch::kInt32);
        prefill_only_input.prefix_lengths        = torch::tensor({0}, torch::kInt32);
        prefill_only_input.lm_output_indexes     = torch::tensor({3}, torch::kInt32);
        prefill_only_input.skip_lm_head          = true;
        prefill_only_input.capture_hidden_states = true;
    }

    /** A disabled sampling request stays greedy even when its configured top_k is not one. */
    stream1->generateConfig()->do_sample = false;
    stream1->generateConfig()->top_k     = 4;

    // set 3 step draft model outputs
    auto draft_input_1  = GptModelInputs{};
    auto draft_input_2  = GptModelInputs{};
    auto draft_input_3  = GptModelInputs{};
    auto draft_output_1 = createRandomGptModelOutputs(1, 4, 2);
    auto draft_output_2 = createRandomGptModelOutputs(1, 4, 2);
    auto draft_output_3 = createRandomGptModelOutputs(1, 4, 2);

    draft_input_1.combo_tokens       = torch::tensor({3}, torch::kInt32);
    draft_input_1.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_1.sequence_lengths   = torch::tensor({2}, torch::kInt32);
    draft_input_1.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_1.last_hidden_states = stream1_hidden_states;

    draft_input_2.combo_tokens       = torch::tensor({2}, torch::kInt32);
    draft_input_2.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_2.sequence_lengths   = torch::tensor({3}, torch::kInt32);
    draft_input_2.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_2.last_hidden_states = draft_output_1.all_hidden_states;

    draft_input_3.combo_tokens       = torch::tensor({1}, torch::kInt32);
    draft_input_3.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_3.sequence_lengths   = torch::tensor({4}, torch::kInt32);
    draft_input_3.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_3.last_hidden_states = draft_output_2.all_hidden_states;

    auto next_draft_input    = GptModelInputs{};
    auto next_draft_output   = GptModelOutputs{};
    next_draft_output.logits = torch::tensor({1.9f, 1.10f, 1.11f, 1.12f}).reshape({(int64_t)batch_size, 4});
    next_draft_output.all_hidden_states =
        torch::tensor({0.1f, 0.1f, 0.2f, 0.22f, 0.3f, 0.33f, 0.0f, 0.0f, 0.0f, 0.0f}).reshape({5, 2});

    next_draft_input.combo_tokens      = torch::tensor({3, 2, 0}, torch::kInt32);
    next_draft_input.input_lengths     = torch::tensor({3}, torch::kInt32);
    next_draft_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes = torch::tensor({2}, torch::kInt32);

    // set fake model outputs
    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3, 2, 1, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({5}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1, 2, 3, 4}, torch::kInt32);

    auto target_prepare_input                    = GptModelInputs{};
    target_prepare_input.input_lengths           = torch::tensor({5}, torch::kInt32);
    target_prepare_input.prefix_lengths          = torch::tensor({2}, torch::kInt32);
    target_prepare_input.sequence_lengths_plus_1 = torch::tensor({3}, torch::kInt32);
    target_prepare_input.lm_output_indexes       = torch::tensor({0}, torch::kInt32);
    components.fake_target_model->setPrepareInputs({target_prepare_input});

    target_output.logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 1.1f, 1.2f, 1.3f, 1.4f, 2.1f, 2.2f,
                                          2.3f, 2.4f, 3.1f, 3.2f, 3.3f, 3.4f, 4.1f, 4.2f, 4.3f, 4.4f})
                               .reshape({(int64_t)(batch_size * (propose_step + 1)), 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f, 0.09f, 0.10f})
            .reshape({(int64_t)(propose_step + 1), 2});
    target_output.mtp_target_hidden_states = target_output.all_hidden_states;
    // Replay returns the current features above even if the model's Python
    // attribute still refers to rows from graph capture.
    components.fake_target_model->setMtpTargetHiddenStates(torch::full_like(target_output.all_hidden_states, -1));

    next_draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 3);

    components.fake_draft_model->setInputs({draft_input_1, draft_input_2, draft_input_3});
    components.fake_draft_model->setOutputs({draft_output_1, draft_output_2, draft_output_3});
    components.fake_draft_model->expectTargetVerify(false);
    components.fake_draft_prefill_model->setInputs({next_draft_input});
    components.fake_draft_prefill_model->setOutputs({next_draft_output});
    components.fake_draft_prefill_model->expectTargetVerify(false);

    if (with_prefill_only) {
        components.fake_target_model->setInputs({prefill_only_input, target_input});
        components.fake_target_model->setOutputs({GptModelOutputs{}, target_output});
    } else {
        components.fake_target_model->setInputs({target_input});
        components.fake_target_model->setOutputs({target_output});
    }

    // set fake sampler outputs
    auto target_sample_all_probs_data = createRandomVector<float>(batch_size * (propose_step + 1) * vocab_size, 1);
    auto sampler_input                = SamplerInputs{target_output.logits};
    auto sampler_output =
        SamplerOutput{torch::tensor({3, 2, 0, 0, 0}, torch::kInt32).reshape({(int64_t)batch_size, 5})};
    sampler_output.all_probs = torch::tensor(target_sample_all_probs_data)
                                   .reshape({(int64_t)batch_size, (int64_t)(propose_step + 1), (int64_t)vocab_size});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // draft sampler output [2, 1, 3, 0]
    auto draft_sampler_output_1    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_2    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_3    = spec::FastTopKSamplerOutput{};
    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{};

    draft_sampler_output_1.token_ids    = torch::tensor({2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_1.all_probs    = torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_2.token_ids    = torch::tensor({1}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_2.all_probs    = torch::tensor({0.0f, 0.0f, 0.0f, 1.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_3.token_ids    = torch::tensor({3}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_3.all_probs    = torch::tensor({1.0f, 0.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});
    next_draft_sampler_output.token_ids = torch::tensor({1}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    next_draft_sampler_output.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});

    components.fake_fast_topk_sampler->setInputs(
        {draft_output_1.logits, draft_output_2.logits, draft_output_3.logits, next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {draft_sampler_output_1, draft_sampler_output_2, draft_sampler_output_3, next_draft_sampler_output});

    // set fake speculative sampler outputs
    auto accept_tokens                           = torch::tensor({{3, 2, 0, 0, 0}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = accept_tokens;
    speculative_sampler_output.accept_tokens     = accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({3}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    auto draft_spec_sample_input                 = SamplerOutput{};
    auto target_spec_sample_input                = SamplerOutput{};

    vector<vector<float>> draft_all_probs_list;
    draft_all_probs_list.push_back(toVec<float>(stream1_draft_token_probs));
    draft_all_probs_list.push_back(toVec<float>(draft_output_1.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_2.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_3.logits));
    draft_spec_sample_input.token_ids  = torch::tensor({3, 2, 1, 3}, torch::kInt32).reshape({1, 4});
    draft_spec_sample_input.all_probs  = torch::tensor(catVectors(draft_all_probs_list)).reshape({4, 4});
    target_spec_sample_input.all_probs = draft_spec_sample_input.all_probs;

    components.fake_speculative_sampler->setInputs({draft_spec_sample_input, target_spec_sample_input});
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    // The active draft model runs the decode proposal steps (the first draft
    // token is carried over from the previous cycle); the next-round draft
    // prefill executes on the dedicated prefill slot.
    auto* active_draft_model       = components.fake_draft_model.get();
    auto* draft_prefill_fake_model = components.fake_draft_prefill_model.get();
    auto* fake_target_model        = components.fake_target_model.get();
    auto* fake_speculative_sampler = components.fake_speculative_sampler.get();

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    // Verify executor was created successfully
    // Mirror the production enqueue path so recorded rows carry request
    // identity, then capture the pre-step cached length (kv before verify) on
    // the same thread that builds the record rows: the decode step reads the
    // same value after waitPreviousBookkeeping, before any update commits new
    // tokens.
    if (config_override && config_override->enable_batch_record) {
        stream1->recordSchedulerEnqueueTime(autil::TimeUtility::currentTimeInMicroSeconds());
    }
    if (out_kv_len_before && !with_prefill_only) {
        *out_kv_len_before = stream1->seqLength() - 1;
    }
    auto status = with_prefill_only ? components.executor->process(ScheduleOutput{{prefill_only_stream, stream1}}) :
                                      components.executor->process(ScheduleOutput{{stream1}});
    ASSERT_TRUE(status.ok());
    if (with_prefill_only) {
        EXPECT_TRUE(prefill_only_stream->hasEvent(StreamEvents::GenerateDone));
        auto prefill_output = prefill_only_stream->nextOutput();
        ASSERT_TRUE(prefill_output.ok());
        ASSERT_EQ(prefill_output.value().generate_outputs.size(), 1);
        EXPECT_TRUE(prefill_output.value().generate_outputs[0].finished);
        EXPECT_EQ(prefill_output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
    }
    const auto& do_sample = fake_speculative_sampler->last_params.do_sample;
    ASSERT_TRUE(do_sample.defined());
    EXPECT_TRUE(do_sample.device().is_cpu());
    ASSERT_EQ(do_sample.scalar_type(), torch::kBool);
    ASSERT_EQ(do_sample.sizes().vec(), (std::vector<int64_t>{1}));
    EXPECT_FALSE(do_sample[0].item<bool>());
    EXPECT_EQ(active_draft_model->forwardCount(), propose_step - 1);
    EXPECT_EQ(draft_prefill_fake_model->forwardCount(), 1u);
    if (with_prefill_only) {
        EXPECT_EQ(fake_target_model->forwardCount(), 2u);
    }
    if (components.executor->useAsyncPrepare()) {
        EXPECT_FALSE(fake_target_model->hasPendingPrepareInputs());
    }

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 2, 0}, {0, 1}, {0.0, 1.0, 0.0, 0.0}, {0.3, 0.33});
}

TEST_F(MtpExecutorTest, testSingleBatchDecode) {
    runSingleBatchDecodeScenario(/*with_prefill_only=*/false);
}

TEST_F(MtpExecutorTest, testPdfusionPrefillOnlyDoesNotSkipSingleBatchDecode) {
    runSingleBatchDecodeScenario(/*with_prefill_only=*/true);
}

TEST_F(MtpExecutorTest, testDecodeSpecLogitsCapReplacesInvalidDraftWithTargetToken) {
    size_t propose_step = 2;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});
    StreamSpecUpdateInfo spec_update_info{
        stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->sampling_state_.logits_processors.push_back(
        std::make_shared<RejectDraftTokenSpecProcessor>(3, stream->outputTokenLen()));

    auto draft_input_1               = GptModelInputs{};
    auto draft_output_1              = GptModelOutputs{};
    draft_input_1.combo_tokens       = torch::tensor({3}, torch::kInt32);
    draft_input_1.input_lengths      = torch::tensor({2}, torch::kInt32);
    draft_input_1.sequence_lengths   = torch::tensor({2}, torch::kInt32);
    draft_input_1.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    draft_input_1.last_hidden_states = stream_hidden_states;
    draft_output_1.logits            = torch::tensor({0.4f, 0.3f, 0.2f, 0.1f}).reshape({1, 4});
    draft_output_1.all_hidden_states = torch::tensor({0.11f, 0.12f}).reshape({1, 2});

    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3, 0}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({3}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1, 2}, torch::kInt32);
    target_output.logits = torch::tensor({0.1f, 0.9f, 0.2f, 0.3f, 0.2f, 0.1f, 0.8f, 0.4f, 0.7f, 0.2f, 0.1f, 0.0f})
                               .reshape({3, 4})
                               .to(torch::kCUDA);
    target_output.all_hidden_states = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f}).reshape({3, 2});

    auto next_draft_input               = GptModelInputs{};
    auto next_draft_output              = GptModelOutputs{};
    next_draft_input.combo_tokens       = torch::tensor({1}, torch::kInt32);
    next_draft_input.input_lengths      = torch::tensor({1}, torch::kInt32);
    next_draft_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    next_draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 1);
    next_draft_output.logits            = torch::tensor({0.2f, 0.1f, 0.8f, 0.0f}).reshape({1, 4});
    next_draft_output.all_hidden_states = torch::tensor({0.21f, 0.22f}).reshape({1, 2});

    components.fake_draft_model->setInputs({draft_input_1, next_draft_input});
    // Transactional targets disable the speculative early async prepare. The
    // draft must instead prepare from the final post-rejection ragged input,
    // after the accept-len cap changed the preliminary 3 to 1.
    components.fake_draft_model->setPrepareInputs({next_draft_input});
    components.fake_draft_model->setOutputs({draft_output_1, next_draft_output});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    auto  transaction_events = std::make_shared<std::vector<std::string>>();
    auto* target_model       = components.fake_target_model.get();
    auto* draft_model        = components.fake_draft_model.get();
    target_model->enableSpeculativeTargetCommit();
    target_model->setEventLog(transaction_events, "target");
    components.fake_draft_model->setEventLog(transaction_events, "draft");

    auto draft_sampler_output_1 = spec::FastTopKSamplerOutput{torch::tensor({1.0f, 0.0f, 0.0f, 0.0f}).reshape({1, 4}),
                                                              torch::tensor({0}, torch::kInt32).reshape({1, 1})};
    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    components.fake_fast_topk_sampler->setInputs({draft_output_1.logits, next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({draft_sampler_output_1, next_draft_sampler_output});

    auto sampler_input         = SamplerInputs{target_output.logits.clone()};
    sampler_input.logits[0][3] = BaseLogitsProcessor::neg_inf;
    auto target_sampler_output = SamplerOutput{torch::tensor({1, 2, 2}, torch::kInt32).reshape({3, 1})};
    target_sampler_output.all_probs =
        torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({3, 4});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({target_sampler_output});

    auto forced_accept_tokens                    = torch::tensor({{3, 0, 0}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = forced_accept_tokens;
    speculative_sampler_output.accept_tokens     = forced_accept_tokens.to(torch::kCUDA);
    // The rejection sampler initially accepts all rows; the logits processor
    // cap lowers the final accepted length to one. The target transaction must
    // observe the capped value, not this preliminary value.
    speculative_sampler_output.accept_len_cpu = torch::tensor({3}, torch::kInt32);
    speculative_sampler_output.accept_len     = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok());

    EXPECT_EQ(toVec<int32_t>(target_model->preparedAcceptLen()), (std::vector<int32_t>{1}));
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 1u);
    EXPECT_FALSE(target_model->speculativeTargetUndoRetained());
    EXPECT_EQ(target_model->prepareAttentionCount(), 1u);
    EXPECT_EQ(draft_model->prepareAttentionCount(), 1u);
    auto target_prepare = std::find(transaction_events->begin(), transaction_events->end(), "target.prepare_attention");
    auto target_forward = std::find(transaction_events->begin(), transaction_events->end(), "target.forward");
    auto prepare_commit =
        std::find(transaction_events->begin(), transaction_events->end(), "target.prepare_target_commit");
    auto finish_commit   = std::find(transaction_events->begin(), transaction_events->end(), "target.commit_target");
    auto finalize_commit = std::find(transaction_events->begin(), transaction_events->end(), "target.finalize_target");
    ASSERT_NE(target_prepare, transaction_events->end());
    ASSERT_NE(target_forward, transaction_events->end());
    ASSERT_NE(prepare_commit, transaction_events->end());
    ASSERT_NE(finish_commit, transaction_events->end());
    ASSERT_NE(finalize_commit, transaction_events->end());
    EXPECT_LT(target_prepare, target_forward);
    EXPECT_LT(target_forward, prepare_commit);
    EXPECT_LT(prepare_commit, finish_commit);
    EXPECT_LT(finish_commit, finalize_commit);
    auto draft_prepare = std::find(finalize_commit + 1, transaction_events->end(), "draft.prepare_attention");
    auto draft_forward = std::find(finalize_commit + 1, transaction_events->end(), "draft.forward");
    ASSERT_NE(draft_prepare, transaction_events->end());
    ASSERT_NE(draft_forward, transaction_events->end());
    EXPECT_LT(draft_prepare, draft_forward);

    checkOutput(stream, {0, 1, 2, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {0.21, 0.22});
}

TEST_F(MtpExecutorTest, testDSparkPrefillUsesCommitOnlyExecutorPolicy) {
    MtpExecutorTestConfig test_config;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::PREFILL;

    auto components = createMtpExecutorComponents(test_config);

    EXPECT_TRUE(components.executor->dspark_prefill_commit_only_);
    EXPECT_FALSE(components.executor->draft_model_);
    EXPECT_FALSE(components.executor->dspark_markov_w1_.defined());
    EXPECT_FALSE(components.executor->dspark_markov_w2_.defined());
}

TEST_F(MtpExecutorTest, testDSparkDecodeKeepsProposalAndMarkovContract) {
    MtpExecutorTestConfig test_config;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.gen_num_per_cycle    = 3;
    test_config.vocab_size_override  = test_config.vocab_size;
    test_config.dspark_mask_token_id = 0;
    test_config.role_type            = RoleType::DECODE;

    auto components = createMtpExecutorComponents(test_config);

    EXPECT_FALSE(components.executor->dspark_prefill_commit_only_);
    EXPECT_TRUE(components.executor->dspark_markov_w1_.defined());
    EXPECT_TRUE(components.executor->dspark_markov_w2_.defined());
}

TEST_F(MtpExecutorTest, testDSparkGammaThreeSpecLogitsVerifyRunsOnAsyncWorker) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;

    auto components = createMtpExecutorComponents(test_config);

    GenerateStreamPtr stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = false;
    stream->generateConfig()->temperature = 0.0f;
    auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buffer->propose_step               = gamma;
    sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
    stream->setSPOutputBuffer(sp_buffer);

    /** PD handoff contains no draft state; decode builds proposals from the committed target anchor. */
    StreamSpecUpdateInfo spec_update_info{
        torch::tensor({{2}}, torch::kInt32), 1, torch::Tensor(), torch::Tensor(), torch::Tensor()};
    stream->specUpdate(spec_update_info);
    EXPECT_TRUE(stream->getProposeToken().empty());
    EXPECT_FALSE(stream->getProposeTokensGpu().defined());

    auto processor = std::make_shared<RejectDraftTokenSpecProcessor>(3, stream->outputTokenLen());
    stream->sampling_state_.logits_processors.push_back(processor);
    const auto main_thread_id = std::this_thread::get_id();

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({2, 2, 1, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({gamma + 1}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::arange(0, gamma + 1, torch::kInt32);

    GptModelOutputs target_output;
    target_output.logits =
        torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.2f, 0.6f, 0.1f, 0.1f, 0.7f, 0.1f, 0.1f, 0.1f})
            .reshape({gamma + 1, vocab_size})
            .to(torch::kCUDA);
    auto target_aux_features =
        torch::arange(0, 2 * (gamma + 1), torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))
            .reshape({gamma + 1, 2});
    target_output.all_hidden_states = target_aux_features;
    components.fake_target_model->setMtpTargetHiddenStates(target_aux_features);
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    auto sampler_input         = SamplerInputs{target_output.logits.clone()};
    sampler_input.logits[0][3] = BaseLogitsProcessor::neg_inf;
    SamplerOutput target_sampler_output{torch::tensor({1, 2, 1, 0}, torch::kInt32).reshape({gamma + 1, 1})};
    target_sampler_output.all_probs = torch::eye(vocab_size, torch::kFloat32).to(torch::kCUDA);

    speculative::SpeculativeSamplerOutput speculative_sampler_output;
    speculative_sampler_output.accept_tokens_cpu = torch::tensor({{1, 0, 0, 0}}, torch::kInt32);
    speculative_sampler_output.accept_tokens     = speculative_sampler_output.accept_tokens_cpu.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({1}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    // Round-head propose call: fixed-width block anchored on the stream's
    // current last token at its own position (committed_end = seq_len - 1),
    // no feature input.
    GptModelInputs draft_input;
    draft_input.combo_tokens      = torch::tensor({2, 0, 0}, torch::kInt32);
    draft_input.input_lengths     = torch::tensor({gamma}, torch::kInt32);
    draft_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    draft_input.lm_output_indexes = torch::arange(0, gamma, torch::kInt32);

    /** COMMIT writes dense verify features; the next prefix excludes rejected rows. */
    GptModelInputs commit_input;
    commit_input.combo_tokens       = target_input.combo_tokens;
    commit_input.input_lengths      = torch::tensor({gamma + 1}, torch::kInt32);
    commit_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    commit_input.lm_output_indexes  = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    commit_input.last_hidden_states = target_aux_features;

    GptModelOutputs commit_output;
    commit_output.hidden_states = torch::zeros({gamma + 1, 2}, torch::kFloat32).to(torch::kCUDA);

    GptModelOutputs draft_output;
    draft_output.logits = torch::tensor({0.1f, 0.2f, 0.9f, 0.3f, 0.1f, 0.8f, 0.2f, 0.3f, 0.1f, 0.2f, 0.3f, 0.9f})
                              .reshape({gamma, vocab_size})
                              .to(torch::kCUDA);
    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});
    components.fake_draft_model->expectTargetVerify(true);
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({commit_output});
    components.fake_draft_prefill_model->expectTargetVerify(true);

    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({target_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_NE(std::thread::id(), processor->invocationThreadId());
    EXPECT_NE(main_thread_id, processor->invocationThreadId());
    EXPECT_EQ((std::vector<int32_t>{2, 1, 3}), processor->observedDraftTokens());
}

TEST_F(MtpExecutorTest, testDSparkDraftUsesFlashInferSamplingAndReturnsExactQ) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = true;
    stream->generateConfig()->top_k       = 0;
    stream->generateConfig()->top_p       = 1.0f;
    stream->generateConfig()->temperature = 0.5f;
    StreamGroups stream_groups({stream});

    auto base_logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.7f, 0.1f, 0.0f, -0.1f})
                           .reshape({1, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors       = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto padded_logits = torch::cat(
        {base_logits.reshape({gamma, vocab_size}),
         torch::full({gamma, 3}, 1000.0f, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))},
        1);

    auto output = components.executor->sampleDSparkDraft(stream_groups, padded_logits, anchors);

    ASSERT_TRUE(output.token_ids.is_cuda());
    ASSERT_EQ((std::vector<int64_t>{1, gamma}), output.token_ids.sizes().vec());
    ASSERT_TRUE(output.all_probs.is_cuda());
    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    EXPECT_FALSE(output.token_ids_are_point_mass);
    EXPECT_TRUE(torch::allclose(output.all_probs, torch::softmax(base_logits / 0.5f, -1), 1e-5, 1e-6));
    auto sampled_q = output.all_probs.gather(2, output.token_ids.to(torch::kLong).unsqueeze(-1));
    EXPECT_TRUE(sampled_q.gt(0).all().item<bool>());
}

TEST_F(MtpExecutorTest, testDSparkDraftZeroTemperatureUsesClampedFullSoftmaxQ) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = true;
    stream->generateConfig()->top_k       = 0;
    stream->generateConfig()->top_p       = 0.8f;
    stream->generateConfig()->temperature = 0.0f;
    StreamGroups stream_groups({stream});

    auto base_logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.2f, 0.4f, 0.3f})
                           .reshape({1, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto output =
        components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);

    ASSERT_FALSE(output.token_ids_are_point_mass);
    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    auto expected_q = torch::softmax(base_logits / 1.0e-6f, -1);
    EXPECT_TRUE(torch::allclose(output.all_probs, expected_q));
    EXPECT_TRUE(torch::isfinite(output.all_probs).all().item<bool>());
    EXPECT_TRUE(torch::allclose(output.all_probs.sum(-1).cpu(), torch::ones({1, gamma})));
    EXPECT_TRUE(torch::equal(output.token_ids.cpu(), expected_q.argmax(-1).to(torch::kInt32).cpu()));
}

TEST_F(MtpExecutorTest, testDSparkDraftGreedyRequestsCollapseQToArgmaxOneHot) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto base_logits = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.2f, 0.4f, 0.3f})
                           .reshape({1, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors    = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto expected_q = torch::softmax(base_logits / 1.0e-6f, -1);

    // do_sample=false is greedy even with a hot request temperature: the target
    // takes its argmax and acceptance requires an exact token match.
    {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        stream->generateConfig()->do_sample   = false;
        stream->generateConfig()->temperature = 1.0f;
        StreamGroups stream_groups({stream});

        auto output =
            components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);
        EXPECT_TRUE(torch::allclose(output.all_probs, expected_q));
        EXPECT_TRUE(torch::equal(output.token_ids.cpu(), expected_q.argmax(-1).to(torch::kInt32).cpu()));
    }

    // top_k=1 is greedy as well regardless of do_sample/temperature.
    {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        stream->generateConfig()->do_sample   = true;
        stream->generateConfig()->top_k       = 1;
        stream->generateConfig()->temperature = 0.7f;
        StreamGroups stream_groups({stream});

        auto output =
            components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);
        EXPECT_TRUE(torch::allclose(output.all_probs, expected_q));
        EXPECT_TRUE(torch::equal(output.token_ids.cpu(), expected_q.argmax(-1).to(torch::kInt32).cpu()));
    }
}

TEST_F(MtpExecutorTest, testDSparkDraftUsesDenseSequentialMarkovDistribution) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;
    constexpr float   top_p      = 0.7f;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = true;
    stream->generateConfig()->top_k       = 0;
    stream->generateConfig()->top_p       = top_p;
    stream->generateConfig()->temperature = 1.0f;
    StreamGroups stream_groups({stream});

    auto cuda_options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto markov_w1 = torch::tensor({0.0f, 0.4f, 0.8f, 1.2f}, torch::kFloat32).reshape({vocab_size, 1}).to(torch::kCUDA);
    auto markov_w2 =
        torch::tensor({-0.5f, -0.1f, 0.3f, 0.7f}, torch::kFloat32).reshape({vocab_size, 1}).to(torch::kCUDA);
    components.executor->dspark_markov_w1_ = markov_w1;
    components.executor->dspark_markov_w2_ = markov_w2;

    auto base_logits = torch::tensor({-10.0f, -10.0f, -10.0f, 10.0f, 0.1f, 0.4f, 0.3f, 0.2f, 0.2f, 0.1f, 0.4f, 0.3f})
                           .reshape({1, gamma, vocab_size})
                           .to(cuda_options);
    auto anchors = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto output =
        components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);

    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    ASSERT_EQ(output.token_ids[0][0].item<int32_t>(), 3);
    auto previous_tokens = anchors.to(torch::kLong);
    for (int64_t step = 0; step < gamma; ++step) {
        auto markov_bias = torch::mm(markov_w1.index_select(0, previous_tokens), markov_w2.transpose(0, 1));
        auto raw_probs   = torch::softmax(base_logits.select(1, step) + markov_bias, -1);
        if (step == 1) {
            auto anchor_bias =
                torch::mm(markov_w1.index_select(0, anchors.to(torch::kLong)), markov_w2.transpose(0, 1));
            EXPECT_FALSE(torch::allclose(raw_probs, torch::softmax(base_logits.select(1, step) + anchor_bias, -1)));
        }
        auto actual_q = output.all_probs.select(1, step);
        EXPECT_TRUE(torch::allclose(actual_q, raw_probs, 1e-5, 1e-6));
        EXPECT_EQ(actual_q.gt(0).sum().item<int64_t>(), vocab_size);
        auto sampled_token = output.token_ids.select(1, step).to(torch::kLong);
        EXPECT_TRUE(actual_q.gather(1, sampled_token.unsqueeze(1)).gt(0).all().item<bool>());
        previous_tokens = std::move(sampled_token);
    }
}

TEST_F(MtpExecutorTest, testDSparkBFloat16MarkovUsesPreviousProposalAtGammaFiveAndSeven) {
    constexpr int32_t batch_size = 2;
    constexpr int32_t vocab_size = 5;
    for (const int32_t gamma: {5, 7}) {
        SCOPED_TRACE(gamma);
        MtpExecutorTestConfig test_config;
        test_config.vocab_size           = vocab_size;
        test_config.gen_num_per_cycle    = gamma;
        test_config.vocab_size_override  = vocab_size;
        test_config.sp_type              = SP_TYPE_DSPARK;
        test_config.dspark_mask_token_id = 0;
        auto components                  = createMtpExecutorComponents(test_config);

        auto first_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        first_stream->generateConfig()->do_sample   = true;
        first_stream->generateConfig()->top_k       = 0;
        first_stream->generateConfig()->top_p       = 0.4f;
        first_stream->generateConfig()->temperature = 0.7f;
        auto second_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {1, 2});
        second_stream->generateConfig()->do_sample   = true;
        second_stream->generateConfig()->top_k       = 0;
        second_stream->generateConfig()->top_p       = 0.9f;
        second_stream->generateConfig()->temperature = 1.7f;
        StreamGroups stream_groups({first_stream, second_stream});

        auto markov_w1 = torch::tensor({0.0f, 0.3f, 0.6f, 0.9f, 1.2f}, torch::kBFloat16)
                             .reshape({vocab_size, 1})
                             .to(torch::kCUDA);
        auto markov_w2 = torch::tensor({-0.4f, -0.2f, 0.0f, 0.2f, 0.4f}, torch::kBFloat16)
                             .reshape({vocab_size, 1})
                             .to(torch::kCUDA);
        components.executor->dspark_markov_w1_ = markov_w1;
        components.executor->dspark_markov_w2_ = markov_w2;

        auto base_logits = torch::zeros(
            {batch_size, gamma, vocab_size}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        // Make the first proposal a different, effectively deterministic token
        // for both streams, so step one must not keep conditioning on anchors.
        base_logits.select(1, 0).select(1, 2).fill_(40.0f);
        auto anchors = torch::tensor({0, 1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

        auto output = components.executor->sampleDSparkDraft(
            stream_groups, base_logits.reshape({batch_size * gamma, vocab_size}), anchors);

        ASSERT_EQ((std::vector<int64_t>{batch_size, gamma, vocab_size}), output.all_probs.sizes().vec());
        EXPECT_EQ((std::vector<int32_t>{2, 2}), toVec<int32_t>(output.token_ids.select(1, 0).cpu()));
        EXPECT_TRUE(torch::allclose(output.all_probs.sum(-1).cpu(), torch::ones({batch_size, gamma})));
        EXPECT_EQ(output.all_probs.gt(0).sum().item<int64_t>(), batch_size * gamma * vocab_size);

        auto previous_tokens = anchors.to(torch::kLong);
        auto temperatures = torch::tensor({0.7f, 1.7f}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))
                                .unsqueeze(1);
        for (int64_t step = 0; step < gamma; ++step) {
            // Preserve BF16 matmul rounding before converting its bias to the
            // FP32 base-logit domain, exactly as sampleDSparkDraft does.
            auto markov_bias =
                torch::mm(markov_w1.index_select(0, previous_tokens), markov_w2.transpose(0, 1)).to(torch::kFloat32);
            auto expected_q = torch::softmax((base_logits.select(1, step) + markov_bias) / temperatures, -1);
            EXPECT_TRUE(torch::allclose(output.all_probs.select(1, step), expected_q, 1e-5, 1e-6));
            if (step == 1) {
                auto anchor_bias =
                    torch::mm(markov_w1.index_select(0, anchors.to(torch::kLong)), markov_w2.transpose(0, 1))
                        .to(torch::kFloat32);
                auto anchor_q = torch::softmax((base_logits.select(1, step) + anchor_bias) / temperatures, -1);
                EXPECT_FALSE(torch::allclose(expected_q, anchor_q));
            }
            previous_tokens = output.token_ids.select(1, step).to(torch::kLong);
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkReducedVocabFeedsMappedTargetTokenIntoMarkovChain) {
    constexpr int32_t gamma             = 2;
    constexpr int32_t draft_vocab_size  = 3;
    constexpr int32_t target_vocab_size = 6;

    const auto cuda_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto       d2t        = torch::tensor({1, 3, 5}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));
    spec::SpeculativeSampler sampler(d2t, gamma);

    auto base_logits = torch::tensor({-100.0f, -100.0f, 100.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32)
                           .reshape({gamma, draft_vocab_size})
                           .to(torch::kCUDA);
    auto anchors     = torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto temperature = torch::ones({1}, cuda_float);
    auto markov_w1   = torch::tensor({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}, torch::kFloat32)
                         .reshape({target_vocab_size, 1})
                         .to(torch::kCUDA);
    auto markov_w2 =
        torch::tensor({-100.0f, 0.0f, 100.0f}, torch::kFloat32).reshape({draft_vocab_size, 1}).to(torch::kCUDA);

    auto output = sampler.sampleDSparkDraft(base_logits, anchors, temperature, markov_w1, markov_w2, draft_vocab_size);

    EXPECT_EQ((std::vector<int32_t>{5, 5}), toVec<int32_t>(output.token_ids.cpu()));
    auto expected_second_q = torch::softmax(torch::tensor({-100.0f, 0.0f, 100.0f}), -1);
    EXPECT_TRUE(torch::allclose(output.all_probs[0][1].cpu(), expected_second_q));
}

TEST_F(MtpExecutorTest, testDecodeOneStepSpecLogitsCapReplacesInvalidDraftWithTargetToken) {
    size_t propose_step = 1;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});
    StreamSpecUpdateInfo spec_update_info{
        stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->sampling_state_.logits_processors.push_back(
        std::make_shared<RejectDraftTokenSpecProcessor>(3, stream->outputTokenLen()));

    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({2}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1}, torch::kInt32);
    target_output.logits =
        torch::tensor({0.1f, 0.9f, 0.2f, 0.3f, 0.7f, 0.2f, 0.1f, 0.0f}).reshape({2, 4}).to(torch::kCUDA);
    target_output.all_hidden_states = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f}).reshape({2, 2});

    auto next_draft_input               = GptModelInputs{};
    auto next_draft_output              = GptModelOutputs{};
    next_draft_input.combo_tokens       = torch::tensor({1}, torch::kInt32);
    next_draft_input.input_lengths      = torch::tensor({1}, torch::kInt32);
    next_draft_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes  = torch::tensor({0}, torch::kInt32);
    next_draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 1);
    next_draft_output.logits            = torch::tensor({0.2f, 0.1f, 0.8f, 0.0f}).reshape({1, 4});
    next_draft_output.all_hidden_states = torch::tensor({0.21f, 0.22f}).reshape({1, 2});

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    components.fake_draft_model->setInputs({next_draft_input});
    components.fake_draft_model->setOutputs({next_draft_output});

    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    components.fake_fast_topk_sampler->setInputs({next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({next_draft_sampler_output});

    auto sampler_input              = SamplerInputs{target_output.logits.clone()};
    sampler_input.logits[0][3]      = BaseLogitsProcessor::neg_inf;
    auto target_sampler_output      = SamplerOutput{torch::tensor({1, 2}, torch::kInt32).reshape({2, 1})};
    target_sampler_output.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({2, 4});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({target_sampler_output});

    auto forced_accept_tokens                    = torch::tensor({{3, 2}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = forced_accept_tokens;
    speculative_sampler_output.accept_tokens     = forced_accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({2}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok());

    checkOutput(stream, {0, 1, 2, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {});
}

TEST_F(MtpExecutorTest, testDraftPrefillReadsHiddenFromActualCommitModel) {
    auto           components   = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto*          commit_model = components.fake_target_model.get();
    auto*          draft_model  = components.fake_draft_model.get();
    GptModelInputs input;
    input.combo_tokens      = torch::tensor({11, 12}, torch::kInt32);
    input.input_lengths     = torch::tensor({2}, torch::kInt32);
    input.prefix_lengths    = torch::tensor({3}, torch::kInt32);
    input.sequence_lengths  = torch::empty({0}, torch::kInt32);
    input.lm_output_indexes = torch::tensor({1}, torch::kInt32);
    GptModelOutputs output;
    output.all_hidden_states = torch::zeros({2, 2});
    auto commit_hidden       = torch::arange(16, torch::kFloat32).reshape({4, 4});
    commit_model->setInputs({input});
    commit_model->setOutputs({output});
    commit_model->setMtpTargetHiddenStates(commit_hidden);
    draft_model->setMtpTargetHiddenStates(torch::full({4, 4}, -1.0f));
    components.executor->sp_prefill_draft_model_ = std::move(components.fake_target_model);
    components.executor->draft_model_            = std::move(components.fake_draft_model);

    auto resolved_output = components.executor->runDraftPrefillForward(input);
    EXPECT_TRUE(torch::equal(resolved_output.all_hidden_states, commit_hidden.narrow(0, 0, 2)));
    EXPECT_EQ(resolved_output.all_hidden_states.data_ptr(), commit_hidden.data_ptr());
    EXPECT_EQ(commit_model->mtp_hidden_requests, (std::vector<int64_t>{2}));
    EXPECT_EQ(commit_model->forwardCount(), 1);
    EXPECT_TRUE(draft_model->mtp_hidden_requests.empty());
    EXPECT_EQ(draft_model->forwardCount(), 0);
}

TEST_F(MtpExecutorTest, testMultiBatchDecode) {
    runMultiBatchDecode(false);
}

TEST_F(MtpExecutorTest, testMultiBatchDecodeCompactsMtpHiddenBuffer) {
    runMultiBatchDecode(true);
}

void MtpExecutorTest::runMultiBatchDecode(bool use_mtp_hidden_buffer) {
    runMultiBatchDecodeScenario(-1, use_mtp_hidden_buffer);
}

void MtpExecutorTest::runMultiBatchDecodeScenario(int seed_mode, bool use_mtp_hidden_buffer) {
    // test multi batch decode not accept & accept all
    // input s1:[0, 1, 2, 3] + [2] s2:[3, 2, 1] + [3]
    // darft s1:[2]+[1,2,3] s2:[3]+[0,2,2]
    // verify [3, 2, 0, 0, 0], [3, 0, 2, 2, 1]
    // accept [3], [3, 0, 2, 2, 1]
    // next draft [1], [2]
    size_t propose_step = 4;
    size_t vocab_size   = 4;
    size_t batch_size   = 2;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size          = vocab_size;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    // Create context stream
    auto stream1_new_tokens        = torch::tensor({{3}}, torch::kInt32);
    auto stream1_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto stream1_draft_token_probs = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}});

    auto stream2_new_tokens        = torch::tensor({{1}}, torch::kInt32);
    auto stream2_hidden_states     = torch::tensor({{2.1f, 2.12f}});
    auto stream2_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});

    StreamSpecUpdateInfo spec_update_info1{
        stream1_new_tokens, 1, torch::tensor({2}, torch::kInt32), stream1_hidden_states, stream1_draft_token_probs};
    StreamSpecUpdateInfo spec_update_info2{
        stream2_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream2_hidden_states, stream2_draft_token_probs};

    GenerateStreamPtr stream1 = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2}, spec_update_info1);

    GenerateStreamPtr stream2 = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {3, 2}, spec_update_info2);

    // set fake model outputs
    // set 3 step draft model outputs
    // darft s1:[2]+[1,2,3] s2:[3]+[0,2,2]
    auto draft_input_1  = GptModelInputs{};
    auto draft_input_2  = GptModelInputs{};
    auto draft_input_3  = GptModelInputs{};
    auto draft_output_1 = createRandomGptModelOutputs(2, 4, 2);
    auto draft_output_2 = createRandomGptModelOutputs(2, 4, 2);
    auto draft_output_3 = createRandomGptModelOutputs(2, 4, 2);

    draft_input_1.combo_tokens       = torch::tensor({2, 3}, torch::kInt32);
    draft_input_1.input_lengths      = torch::tensor({3, 2}, torch::kInt32);
    draft_input_1.sequence_lengths   = torch::tensor({3, 2}, torch::kInt32);
    draft_input_1.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    draft_input_1.last_hidden_states = torch::tensor({0.03f, 0.04f, 2.1f, 2.12f}).reshape({2, 2});

    draft_input_2.combo_tokens       = torch::tensor({1, 0}, torch::kInt32);
    draft_input_2.input_lengths      = torch::tensor({3, 2}, torch::kInt32);
    draft_input_2.sequence_lengths   = torch::tensor({4, 3}, torch::kInt32);
    draft_input_2.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    draft_input_2.last_hidden_states = draft_output_1.all_hidden_states;

    draft_input_3.combo_tokens       = torch::tensor({2, 2}, torch::kInt32);
    draft_input_3.input_lengths      = torch::tensor({3, 2}, torch::kInt32);
    draft_input_3.sequence_lengths   = torch::tensor({5, 4}, torch::kInt32);
    draft_input_3.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    draft_input_3.last_hidden_states = draft_output_2.all_hidden_states;

    // accept [3], [3, 0, 2, 2, 1]
    auto next_draft_input  = GptModelInputs{};
    auto next_draft_output = GptModelOutputs{};
    next_draft_output.logits =
        torch::tensor({1.9f, 1.10f, 1.11f, 1.12f, 2.9f, 2.10f, 2.11f, 2.12f}).reshape({(int64_t)batch_size, 4});
    next_draft_output.all_hidden_states =
        torch::tensor({0.1f, 0.11f, 1.1f, 1.11f, 1.2f, 1.22f, 1.3f, 1.33f, 1.4f, 1.44f, 1.5f, 1.55f}).reshape({6, 2});

    next_draft_input.combo_tokens      = torch::tensor({3, 3, 0, 2, 2, 1}, torch::kInt32);
    next_draft_input.input_lengths     = torch::tensor({1, 5}, torch::kInt32);
    next_draft_input.prefix_lengths    = torch::tensor({3, 2}, torch::kInt32);
    next_draft_input.lm_output_indexes = torch::tensor({0, 5}, torch::kInt32);

    // set target model
    // verify [3, 2, 0, 0, 0], [3, 0, 2, 2, 1]
    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({3, 2, 1, 2, 3, 1, 3, 0, 2, 2}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({5, 5}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({3, 2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, torch::kInt32);

    target_output.logits =
        torch::tensor({0.1f,  0.2f,  0.3f,  0.4f,  1.1f,  1.2f,  1.3f,  1.4f,  2.1f,  2.2f,  2.3f,  2.4f,  3.1f,  3.2f,
                       3.3f,  3.4f,  4.1f,  4.2f,  4.3f,  4.4f,  -0.1f, -0.2f, -0.3f, -0.4f, -1.1f, -1.2f, -1.3f, -1.4f,
                       -2.1f, -2.2f, -2.3f, -2.4f, -3.1f, -3.2f, -3.3f, -3.4f, -4.1f, -4.2f, -4.3f, -4.4f})
            .reshape({(int64_t)(batch_size * (propose_step + 1)), 4});
    target_output.all_hidden_states =
        torch::tensor({0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f, 0.08f, 0.09f, 0.10f,
                       0.11f, 0.12f, 0.13f, 0.14f, 0.15f, 0.16f, 0.17f, 0.18f, 0.19f, 0.20f})
            .reshape({(int64_t)(batch_size * (propose_step + 1)), 2});

    auto target_hidden = target_output.all_hidden_states;
    if (use_mtp_hidden_buffer) {
        /** Extra capacity and distinct values expose both fallback misuse and a post-COMPACT prefix overwrite. */
        auto mtp_hidden_buffer = torch::arange(24, torch::kFloat32).reshape({12, 2}) + 100;
        components.fake_target_model->setMtpTargetHiddenStates(mtp_hidden_buffer);
        target_hidden = mtp_hidden_buffer.narrow(0, 0, 10);
    }
    next_draft_input.last_hidden_states = torch::cat({target_hidden.narrow(0, 0, 1), target_hidden.narrow(0, 5, 5)});

    auto*      draft_model    = components.fake_draft_model.get();
    FakeModel* seed_model     = nullptr;
    auto       snapshot       = torch::tensor({{11, 12}, {21, 22}}, torch::kInt32).to(torch::kCUDA);
    auto       previous_seeds = torch::tensor({{31, 32}, {41, 42}}, torch::kInt32).to(torch::kCUDA);
    if (seed_mode >= 0) {
        components.executor->mtp_indexer_share_enabled_ = true;
        components.executor->mtp_indexer_topk_          = 2;
        draft_model->indexer_snapshot_                  = snapshot;
        // Request order differs from the previous batch's seed row order.
        auto state1                 = stream1->getMtpAsyncDeviceState();
        state1.mtp_indexer_topk_gpu = previous_seeds.narrow(0, 1, 1);
        stream1->setMtpAsyncDeviceState(state1);
        if (seed_mode == 1) {
            auto state2                 = stream2->getMtpAsyncDeviceState();
            state2.mtp_indexer_topk_gpu = previous_seeds.narrow(0, 0, 1);
            stream2->setMtpAsyncDeviceState(state2);
        }
    }
    if (seed_mode == 0) {
        auto seed  = std::make_unique<FakeModel>();
        seed_model = seed.get();
        seed->setInputs({draft_input_1});
        seed->setOutputs({draft_output_1});
        components.executor->seed_decode_draft_model_ = std::move(seed);
        draft_model->setInputs({draft_input_2, draft_input_3, next_draft_input});
        draft_model->setOutputs({draft_output_2, draft_output_3, next_draft_output});
    } else {
        draft_model->setInputs({draft_input_1, draft_input_2, draft_input_3, next_draft_input});
        draft_model->setOutputs({draft_output_1, draft_output_2, draft_output_3, next_draft_output});
    }

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    // set draft sampler outputs
    // darft s1:[2]+[1,2,3] s2:[3]+[0,2,2]
    // next draft [1], [2]
    auto draft_sampler_output_1    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_2    = spec::FastTopKSamplerOutput{};
    auto draft_sampler_output_3    = spec::FastTopKSamplerOutput{};
    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{};

    draft_sampler_output_1.token_ids = torch::tensor({1, 0}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_1.all_probs =
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_2.token_ids = torch::tensor({2, 2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_2.all_probs =
        torch::tensor({0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}).reshape({(int64_t)batch_size, 4});
    draft_sampler_output_3.token_ids = torch::tensor({3, 2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_3.all_probs =
        torch::tensor({1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});
    next_draft_sampler_output.token_ids = torch::tensor({1, 2}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    next_draft_sampler_output.all_probs =
        torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}).reshape({(int64_t)batch_size, 4});

    components.fake_fast_topk_sampler->setInputs(
        {draft_output_1.logits, draft_output_2.logits, draft_output_3.logits, next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {draft_sampler_output_1, draft_sampler_output_2, draft_sampler_output_3, next_draft_sampler_output});

    // set fake sampler outputs
    auto target_sample_all_probs_data = createRandomVector<float>(batch_size * (propose_step + 1) * vocab_size, 1);
    auto sampler_input                = SamplerInputs{target_output.logits};
    auto sampler_output =
        SamplerOutput{torch::tensor({3, 2, 0, 0, 0, 3, 0, 2, 2, 1}, torch::kInt32).reshape({(int64_t)batch_size, 5})};
    sampler_output.all_probs = torch::tensor(target_sample_all_probs_data)
                                   .reshape({(int64_t)batch_size, (int64_t)(propose_step + 1), (int64_t)vocab_size});
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    // set fake speculative sampler outputs
    auto accept_tokens                           = torch::tensor({{3, 0, 0, 0, 0}, {3, 0, 2, 2, 1}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = accept_tokens;
    speculative_sampler_output.accept_tokens     = accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({1, 5}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    auto draft_spec_sample_input                 = SamplerOutput{};
    auto target_spec_sample_input                = SamplerOutput{};

    vector<vector<float>> draft_all_probs_list;
    draft_all_probs_list.push_back({0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0});
    draft_all_probs_list.push_back(toVec<float>(draft_output_1.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_2.logits));
    draft_all_probs_list.push_back(toVec<float>(draft_output_3.logits));
    draft_spec_sample_input.token_ids = torch::tensor({2, 1, 2, 3, 3, 0, 2, 2}, torch::kInt32).reshape({2, 4});
    draft_spec_sample_input.all_probs = torch::tensor(catVectors(draft_all_probs_list)).reshape({4, 8});
    target_spec_sample_input.all_probs =
        torch::tensor(target_sample_all_probs_data)
            .reshape({(int64_t)batch_size, (int64_t)(propose_step + 1), (int64_t)vocab_size});

    components.fake_speculative_sampler->setInputs({draft_spec_sample_input, target_spec_sample_input});
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    auto* target_model = components.fake_target_model.get();

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    // Verify executor was created successfully
    auto status = components.executor->process(ScheduleOutput{{stream1, stream2}});
    ASSERT_TRUE(status.ok());
    if (seed_mode >= 0) {
        if (seed_mode == 1) {
            EXPECT_TRUE(torch::equal(draft_model->loaded_indexer_seed_, previous_seeds.flip({0})));
            EXPECT_EQ(draft_model->forwardCount(), 4);
        } else {
            EXPECT_FALSE(draft_model->loaded_indexer_seed_.defined());
            EXPECT_EQ(seed_model->forwardCount(), 1);
            EXPECT_EQ(draft_model->forwardCount(), 3);
        }
        snapshot.zero_();
        EXPECT_EQ(toVec<int>(stream1->getMtpAsyncDeviceState().mtp_indexer_topk_gpu.cpu()), (vector<int>{11, 12}));
        EXPECT_EQ(toVec<int>(stream2->getMtpAsyncDeviceState().mtp_indexer_topk_gpu.cpu()), (vector<int>{21, 22}));
    }

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 3}, {3, 1}, {0, 1, 0, 0}, {0.1, 0.11});
    checkOutput(stream2, {3, 2, 1, 3, 0, 2, 2, 1}, {1, 2}, {0.0, 1.0, 0.0, 0.0}, {1.5, 1.55});
    EXPECT_EQ(target_model->mtp_hidden_requests, (std::vector<int64_t>{10}));
}

TEST_F(MtpExecutorTest, testIndexerSeedsFollowRequestOrderAndSnapshotIsIsolated) {
    runMultiBatchDecodeScenario(1);
}

TEST_F(MtpExecutorTest, testMissingIndexerSeedUsesSeedGraphOnlyForFirstProposal) {
    runMultiBatchDecodeScenario(0);
}

TEST_F(MtpExecutorTest, testDraftModelDecodeExpandsTargetVerifyPositionIds) {
    size_t propose_step = 4;
    size_t batch_size   = 2;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle      = propose_step;
    test_config.vocab_size_override    = vocab_size;
    test_config.mm_position_ids_style  = MROPE;
    test_config.position_id_len_factor = 3;
    auto components                    = createMtpExecutorComponents(test_config);

    auto stream_model_config                                  = components.model_config;
    stream_model_config.mm_model_config.mm_position_ids_style = MROPE;
    stream_model_config.attn_config.rope_config.index_factor  = 3;
    auto stream1                                              = createContextStream(
        stream_model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3, 0, 1});
    auto stream2 = createContextStream(
        stream_model_config, components.runtime_config, components.resource_context, {1, 2, 3, 0, 1, 2, 3, 0});
    stream1->setContextPositionIds(torch::tensor({0, 0, 0}, torch::kInt32));
    stream2->setContextPositionIds(torch::tensor({0, 0, 0}, torch::kInt32));

    auto sp_output_buffer1    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer1->tokens = torch::tensor({10, 11}, torch::kInt32).reshape({1, 2});
    stream1->setSPOutputBuffer(sp_output_buffer1);

    auto sp_output_buffer2    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer2->tokens = torch::tensor({20, 21}, torch::kInt32).reshape({1, 2});
    stream2->setSPOutputBuffer(sp_output_buffer2);

    StreamGroups stream_groups({stream1, stream2});

    GptModelInputs model_input;
    model_input.combo_tokens       = torch::tensor({11, 21}, torch::kInt32);
    model_input.input_lengths      = torch::tensor({5, 6}, torch::kInt32);
    model_input.sequence_lengths   = torch::tensor({5, 7}, torch::kInt32);
    model_input.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
    model_input.last_hidden_states = torch::tensor({0.1f, 0.2f, 1.1f, 1.2f}, torch::kFloat32).reshape({2, 2});
    model_input.combo_position_ids = torch::tensor({5, 5, 5, 7, 7, 7}, torch::kInt32);

    auto makeDraftInput = [](std::vector<int> combo_tokens,
                             std::vector<int> sequence_lengths,
                             torch::Tensor    last_hidden_states,
                             std::vector<int> combo_position_ids = {}) {
        GptModelInputs input;
        input.combo_tokens       = torch::tensor(combo_tokens, torch::kInt32);
        input.input_lengths      = torch::tensor({5, 6}, torch::kInt32);
        input.sequence_lengths   = torch::tensor(sequence_lengths, torch::kInt32);
        input.lm_output_indexes  = torch::tensor({0, 1}, torch::kInt32);
        input.last_hidden_states = std::move(last_hidden_states);
        if (!combo_position_ids.empty()) {
            input.combo_position_ids = torch::tensor(combo_position_ids, torch::kInt32);
        }
        return input;
    };

    auto draft_output_1 = createRandomGptModelOutputs(batch_size, vocab_size, 2);
    auto draft_output_2 = createRandomGptModelOutputs(batch_size, vocab_size, 2);
    auto draft_output_3 = createRandomGptModelOutputs(batch_size, vocab_size, 2);

    components.fake_draft_model->setInputs({
        makeDraftInput({11, 21}, {5, 7}, model_input.last_hidden_states, {5, 5, 5, 7, 7, 7}),
        makeDraftInput({12, 22}, {6, 8}, draft_output_1.all_hidden_states, {6, 6, 6, 8, 8, 8}),
        makeDraftInput({13, 23}, {7, 9}, draft_output_2.all_hidden_states, {7, 7, 7, 9, 9, 9}),
    });
    components.fake_draft_model->setOutputs({draft_output_1, draft_output_2, draft_output_3});

    spec::FastTopKSamplerOutput draft_sampler_output_1;
    draft_sampler_output_1.token_ids = torch::tensor({12, 22}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_1.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}, torch::kFloat32)
                                           .reshape({(int64_t)batch_size, (int64_t)vocab_size});

    spec::FastTopKSamplerOutput draft_sampler_output_2;
    draft_sampler_output_2.token_ids = torch::tensor({13, 23}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_2.all_probs = torch::tensor({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f}, torch::kFloat32)
                                           .reshape({(int64_t)batch_size, (int64_t)vocab_size});

    spec::FastTopKSamplerOutput draft_sampler_output_3;
    draft_sampler_output_3.token_ids = torch::tensor({14, 24}, torch::kInt32).reshape({(int64_t)batch_size, 1});
    draft_sampler_output_3.all_probs = torch::tensor({0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32)
                                           .reshape({(int64_t)batch_size, (int64_t)vocab_size});

    components.fake_fast_topk_sampler->setInputs({draft_output_1.logits, draft_output_2.logits, draft_output_3.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {draft_sampler_output_1, draft_sampler_output_2, draft_sampler_output_3});

    components.executor->setDraftModel(std::move(components.fake_draft_model));
    components.executor->setFastTopKSampler(std::move(components.fake_fast_topk_sampler));

    std::vector<torch::Tensor> draft_probs_list;
    torch::Tensor              draft_token_ids_t;
    int64_t                    model_forward_us = 0;
    components.executor->draftModelDecode(
        model_input, stream_groups, draft_probs_list, draft_token_ids_t, model_forward_us);

    EXPECT_EQ((std::vector<int>{10, 11, 12, 13, 14, 20, 21, 22, 23, 24}), toVec<int>(model_input.combo_tokens));
    EXPECT_EQ((std::vector<int>{5, 5}), toVec<int>(model_input.input_lengths));
    // Without an explicit prefix, target verification resumes at the same
    // cache position as the first shifted draft write.
    EXPECT_EQ((std::vector<int>{5, 7}), toVec<int>(model_input.prefix_lengths));
    EXPECT_EQ(0, model_input.sequence_lengths.numel());
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}), toVec<int>(model_input.lm_output_indexes));

    EXPECT_EQ((std::vector<int>{5, 5, 5, 6, 6, 6, 7, 7, 7, 8,  8,  8,  9,  9,  9,
                                7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11}),
              toVec<int>(model_input.combo_position_ids));

    // Multimodal decode retains a B-row mask; target verification consumes
    // B * (gamma + 1) generated text rows and must not reuse that mask.
    model_input.text_tokens_mask = torch::ones({(int64_t)batch_size}, torch::kInt32);
    components.fake_target_model->setInputs({model_input});
    components.fake_target_model->setOutputs(
        {createRandomGptModelOutputs(batch_size * (propose_step + 1), vocab_size, 2)});
    components.fake_target_model->forward_hook = [](GptModelInputs& inputs) {
        EXPECT_TRUE(inputs.is_target_verify);
        EXPECT_FALSE(inputs.text_tokens_mask.defined());
    };
    components.executor->setTargetModel(std::move(components.fake_target_model));
    components.executor->runTargetVerifyForward(model_input, stream_groups);
}

TEST_F(MtpExecutorTest, testDSparkDraftMasksInvalidTemperatureAndUsesProbabilitySampling) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 6;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stochastic_stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto config         = stochastic_stream->generateConfig();
    config->do_sample   = true;
    config->top_k       = 0;
    config->temperature = std::numeric_limits<float>::quiet_NaN();
    StreamGroups stream_groups({stochastic_stream});

    auto base_logits = torch::tensor({6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f}, torch::kFloat32).repeat({gamma, 1});
    base_logits      = base_logits.to(torch::kCUDA);
    auto anchors     = torch::tensor({1}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto output = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);

    EXPECT_FLOAT_EQ(config->temperature, 1.0f);
    ASSERT_FALSE(output.token_ids_are_point_mass);
    ASSERT_EQ((std::vector<int64_t>{1, gamma, vocab_size}), output.all_probs.sizes().vec());
    EXPECT_TRUE(output.token_ids.ge(0).all().item<bool>());
    EXPECT_TRUE(output.token_ids.lt(vocab_size).all().item<bool>());
    auto expected_q = torch::softmax(base_logits.reshape({1, gamma, vocab_size}), -1);
    EXPECT_TRUE(torch::allclose(output.all_probs, expected_q));

    config->temperature  = -1.0f;
    auto negative_output = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);
    EXPECT_FLOAT_EQ(config->temperature, 1.0f);
    EXPECT_TRUE(torch::allclose(negative_output.all_probs, expected_q));
}

TEST_F(MtpExecutorTest, testDSparkFakeDecodeStartsWithoutProposalState) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 16;

    ModelConfig     model_config;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;
    model_config.max_seq_len = 64;
    model_config.vocab_size  = vocab_size;
    model_config.hidden_size = 8;
    model_config.data_type   = TYPE_FP16;

    auto stream =
        MtpExecutor::createMinFakeDecodeStream(gamma, model_config, runtime_config, resource_context, vocab_size, true);
    auto sp_buffer = stream->getSPOutputBuffer();
    ASSERT_NE(sp_buffer, nullptr);
    EXPECT_EQ((std::vector<int64_t>{1, 1}), sp_buffer->tokens.sizes().vec());
    EXPECT_FALSE(sp_buffer->all_probs.defined());
    EXPECT_FALSE(sp_buffer->hidden_states.defined());
    EXPECT_FALSE(stream->getProposeTokensGpu().defined());

    StreamSpecUpdateInfo update_info{
        torch::tensor({7}, torch::kInt32).reshape({1, 1}), 1, torch::Tensor(), torch::Tensor(), torch::Tensor()};
    update_info.speculative_propose_step = 3;
    update_info.accepted_draft_tokens    = 2;
    stream->specUpdate(update_info);

    EXPECT_EQ((std::vector<int32_t>{7}), toVec<int32_t>(sp_buffer->tokens));
    EXPECT_TRUE(stream->getProposeToken().empty());
    EXPECT_EQ(stream->spIterCount(), 1);
    EXPECT_EQ((std::vector<int32_t>{1, 1, 0}), stream->speculativeAcceptedTokensPerPos());
}

TEST_F(MtpExecutorTest, testFakeDecodeUsesHyperConnectionInputHiddenSize) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 16;

    ModelConfig     model_config;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;
    model_config.max_seq_len = 64;
    model_config.vocab_size  = vocab_size;
    model_config.hidden_size = 8;
    model_config.hc_mult     = 4;
    model_config.data_type   = TYPE_FP16;

    auto stream = MtpExecutor::createMinFakeDecodeStream(
        gamma, model_config, runtime_config, resource_context, vocab_size, false);
    auto sp_buffer = stream->getSPOutputBuffer();
    ASSERT_NE(sp_buffer, nullptr);
    ASSERT_TRUE(sp_buffer->hidden_states.defined());
    EXPECT_EQ((std::vector<int64_t>{1, 32}), sp_buffer->hidden_states.sizes().vec());
}

TEST_F(MtpExecutorTest, MixedPreviousTargetTokensUseDeviceStateWithoutBookkeepingWait) {
    auto components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto steady =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto fresh =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {1, 2});
    auto stale    = std::make_shared<SpeculativeExecutorStreamOutput>();
    stale->tokens = torch::tensor({-999}, torch::kInt32);
    steady->setSPOutputBuffer(stale);
    auto initial    = std::make_shared<SpeculativeExecutorStreamOutput>();
    initial->tokens = torch::tensor({20}, torch::kInt32);
    fresh->setSPOutputBuffer(initial);
    GenerateStream::MtpAsyncDeviceState state;
    state.accept_tokens_gpu = torch::tensor({10, 11, 12}, torch::kInt32).cuda();
    state.accept_len_gpu    = torch::tensor({2}, torch::kInt32).cuda();
    steady->setMtpAsyncDeviceState(state);
    steady->incPendingAsyncBookkeeping();
    bool          from_device = false;
    torch::Tensor result;
    try {
        result = components.executor->gatherPreviousTargetTokens(StreamGroups({steady, fresh}), 2, true, from_device);
    } catch (...) {
        steady->decPendingAsyncBookkeepingAndMaybeRelease();
        throw;
    }
    // No worker will finish until the call above returns, so an inserted join
    // would deadlock. The poisoned host row must never reach the output.
    EXPECT_TRUE(steady->hasPendingAsyncBookkeeping());
    steady->decPendingAsyncBookkeepingAndMaybeRelease();
    EXPECT_TRUE(from_device);
    EXPECT_EQ((std::vector<int>{11, 20}), toVec<int>(result));
    initial->tokens.fill_(21);
    result = components.executor->gatherPreviousTargetTokens(StreamGroups({fresh}), 1, true, from_device);
    EXPECT_FALSE(from_device);
    EXPECT_EQ((std::vector<int>{21}), toVec<int>(result));
}

TEST_F(MtpExecutorTest, HostTargetStatusDoesNotAllocateDeviceStatusAndPropagatesFailure) {
    auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* model      = components.fake_target_model.get();
    model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    components.executor->parallelism_config_.tp_size = 2;
    std::vector<bool> seen;
    model->host_status_reducer = [&seen](bool ok) -> std::optional<bool> {
        seen.push_back(ok);
        return false;
    };
    EXPECT_FALSE(components.executor->reduceSpeculativeTargetPrepareStatus(true));
    EXPECT_FALSE(components.executor->reduceSpeculativeTargetPrepareStatus(false));
    EXPECT_EQ(seen, (std::vector<bool>{true, false}));
    model->host_status_reducer = [](bool ok) -> std::optional<bool> { return ok; };
    EXPECT_TRUE(components.executor->reduceSpeculativeTargetPrepareStatus(true));
    model->host_status_reducer = [](bool) -> std::optional<bool> { throw std::runtime_error("poisoned host status"); };
    EXPECT_THROW(components.executor->reduceSpeculativeTargetPrepareStatus(true), std::runtime_error);
    model->host_status_reducer = {};
    EXPECT_THROW(components.executor->reduceSpeculativeTargetPrepareStatus(true), std::runtime_error);
    // TP1 remains local and never enters the transport, even when configured.
    components.executor->parallelism_config_.tp_size = 1;
    EXPECT_TRUE(components.executor->reduceSpeculativeTargetPrepareStatus(true));
    EXPECT_FALSE(components.executor->reduceSpeculativeTargetPrepareStatus(false));
}

TEST_F(MtpExecutorTest, testSpeculativeTargetCommitDefaultIsNoop) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_TRUE(status.ok());
    EXPECT_FALSE(target_model->preparedAcceptLen().defined());
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 0u);
}

TEST_F(MtpExecutorTest, testLocalSamplingFailureRendezvousAbortsWithoutCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        return local_ok;
    };

    auto status = components.executor->rendezvousSpeculativeTargetSamplingStatus(
        absl::InternalError("injected local sampling failure"));
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
    EXPECT_EQ(std::string(status.message()), "speculative target sampling/cap failed on at least one TP rank");
    EXPECT_EQ(reduction_count, 2u);  // sampling readiness, then rollback consensus
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
}

TEST_F(MtpExecutorTest, testRemoteSpecLogitsLaunchFailureRendezvousAbortsBeforeTargetForward) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        if (reduction_count == 1) {
            EXPECT_TRUE(local_ok);
            return false;  // Simulate rank 0 failing event/check/async launch.
        }
        return local_ok;
    };

    auto status = components.executor->rendezvousSpeculativeTargetPhaseStatus(absl::OkStatus(), "spec-logits launch");
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
    EXPECT_EQ(std::string(status.message()), "speculative target spec-logits launch failed on at least one TP rank");
    EXPECT_EQ(reduction_count, 2u);  // launch readiness, then rollback consensus
    EXPECT_EQ(target_model->forwardCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
}

TEST_F(MtpExecutorTest, testRemoteSamplingFailureRendezvousAbortsWithoutCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        if (reduction_count == 1) {
            EXPECT_TRUE(local_ok);
            return false;  // Simulate another TP rank failing sampling.
        }
        return local_ok;
    };

    auto status = components.executor->rendezvousSpeculativeTargetSamplingStatus(absl::OkStatus());
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
    EXPECT_EQ(std::string(status.message()), "speculative target sampling/cap failed on at least one TP rank");
    EXPECT_EQ(reduction_count, 2u);  // sampling readiness, then rollback consensus
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
}

TEST_F(MtpExecutorTest, testSamplingFailureWithoutHooksPreservesLocalStatus) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        return local_ok;
    };
    const auto local_status = absl::InvalidArgumentError("legacy no-hook sampling failure");

    auto status = components.executor->rendezvousSpeculativeTargetSamplingStatus(local_status);
    EXPECT_EQ(status, local_status);
    EXPECT_EQ(reduction_count, 0u);
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 0u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetPrepareFailureAbortsBeforeCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit("injected prepare failure");
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("injected prepare failure"), std::string::npos);
    EXPECT_EQ(toVec<int32_t>(target_model->preparedAcceptLen()), (std::vector<int32_t>{2}));
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetPrepareExceptionBecomesStatusAndAborts) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    target_model->setSpeculativeTargetPrepareThrows(true);
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("injected prepare exception"), std::string::npos);
    EXPECT_EQ(toVec<int32_t>(target_model->preparedAcceptLen()), (std::vector<int32_t>{2}));
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetInvalidAcceptLenRendezvousBeforeReturn) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        return local_ok;
    };
    auto invalid_accept_len = torch::tensor({2}, torch::kInt32);

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(invalid_accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("accept_len validation failed"), std::string::npos);
    EXPECT_EQ(reduction_count, 2u);  // readiness failure, then rollback consensus
    EXPECT_FALSE(target_model->preparedAcceptLen().defined());
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 0u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
}

TEST_F(MtpExecutorTest, testSpeculativeTargetCommitExceptionRollsBack) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    target_model->setSpeculativeTargetCommitThrows(true);
    components.executor->setTargetModel(std::move(components.fake_target_model));
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("injected commit exception"), std::string::npos);
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
    EXPECT_FALSE(target_model->speculativeTargetStateCommitted());
    EXPECT_FALSE(target_model->speculativeTargetUndoRetained());
}

TEST_F(MtpExecutorTest, testSpeculativeTargetPeerCommitFailureRollsBackLocalCommit) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 2;
    auto components               = createMtpExecutorComponents(test_config);

    auto* target_model = components.fake_target_model.get();
    target_model->enableSpeculativeTargetCommit();
    components.executor->setTargetModel(std::move(components.fake_target_model));
    size_t reduction_count                                           = 0;
    components.executor->speculative_target_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        if (reduction_count == 3) {
            return false;  // Simulate another TP rank failing tentative commit.
        }
        return local_ok;
    };
    auto accept_len = torch::tensor({2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto status = components.executor->prepareAndCommitSpeculativeTargetState(accept_len, 1);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.ToString().find("commit failed on at least one TP rank"), std::string::npos);
    EXPECT_EQ(reduction_count, 4u);  // readiness, prepare, commit, rollback
    EXPECT_EQ(target_model->speculativeTargetCommitCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetAbortCount(), 1u);
    EXPECT_EQ(target_model->speculativeTargetFinalizeCount(), 0u);
    EXPECT_FALSE(target_model->speculativeTargetStateCommitted());
    EXPECT_FALSE(target_model->speculativeTargetUndoRetained());
}

TEST_F(MtpExecutorTest, DispatchStateUsesAcceptedLengths) {
    /** Rejected rows must not advance state; derive sequence lengths and hidden indexes from accepted counts. */
    const int64_t batch_size = 8;
    auto          cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto          cuda_i64   = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    auto accept_len   = torch::tensor({3, 1, 5, 2, 4, 1, 3, 2}, cuda_i32);
    auto prev_seq_len = torch::tensor({100, 200, 50, 300, 150, 400, 75, 250}, cuda_i32);
    auto next_seq_len = torch::empty({batch_size}, cuda_i32);
    auto hidden_idx   = torch::empty({batch_size}, cuda_i64);

#if USING_CUDA
    invokeMtpDispatchStatePrepare(
        accept_len, prev_seq_len, next_seq_len, hidden_idx, batch_size, at::cuda::getCurrentCUDAStream().stream());
    cudaDeviceSynchronize();
#endif

    auto expected_next = (prev_seq_len + accept_len).cpu();
    auto actual_next   = next_seq_len.cpu();
    EXPECT_TRUE(torch::equal(actual_next, expected_next)) << "next_seq_len mismatch:\n"
                                                          << actual_next << "\nvs expected:\n"
                                                          << expected_next;

    auto expected_idx = (accept_len.to(torch::kInt64) - 1).cpu();
    auto actual_idx   = hidden_idx.cpu();
    EXPECT_TRUE(torch::equal(actual_idx, expected_idx)) << "hidden_idx mismatch:\n"
                                                        << actual_idx << "\nvs expected:\n"
                                                        << expected_idx;
}

TEST_F(MtpExecutorTest, testDispatchStatePrepareBenchmark) {
    // Micro-benchmark: compare per-stream scalar ops vs batched approach
    const int64_t batch_size = 128;
    const int     iterations = 1000;
    auto          cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto          cuda_i64   = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    auto accept_len   = torch::randint(1, 5, {batch_size}, cuda_i32);
    auto prev_seq_len = torch::randint(10, 1000, {batch_size}, cuda_i32);

    // Pre-allocate output buffers
    auto next_seq_len = torch::empty({batch_size}, cuda_i32);
    auto hidden_idx   = torch::empty({batch_size}, cuda_i64);

    // Warm up
    for (int i = 0; i < 10; i++) {
#if USING_CUDA
        invokeMtpDispatchStatePrepare(
            accept_len, prev_seq_len, next_seq_len, hidden_idx, batch_size, at::cuda::getCurrentCUDAStream().stream());
#endif
    }
#if USING_CUDA
    cudaDeviceSynchronize();
#endif

    // Benchmark batched approach (fused kernel)
    auto start_batched = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
#if USING_CUDA
        invokeMtpDispatchStatePrepare(
            accept_len, prev_seq_len, next_seq_len, hidden_idx, batch_size, at::cuda::getCurrentCUDAStream().stream());
#endif
    }
#if USING_CUDA
    cudaDeviceSynchronize();
#endif
    auto end_batched = std::chrono::high_resolution_clock::now();
    auto us_batched  = std::chrono::duration_cast<std::chrono::microseconds>(end_batched - start_batched).count();

    // Benchmark per-stream scalar approach (old way)
    auto start_scalar = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
        for (int64_t j = 0; j < batch_size; j++) {
            auto al_slice     = accept_len.narrow(0, j, 1);
            auto prev_slice   = prev_seq_len.narrow(0, j, 1);
            auto next_slice   = (prev_slice + al_slice).to(torch::kInt32);
            auto hidden_slice = (al_slice - 1).to(torch::kLong);
            (void)next_slice;
            (void)hidden_slice;
        }
    }
#if USING_CUDA
    cudaDeviceSynchronize();
#endif
    auto end_scalar = std::chrono::high_resolution_clock::now();
    auto us_scalar  = std::chrono::duration_cast<std::chrono::microseconds>(end_scalar - start_scalar).count();

    double speedup = static_cast<double>(us_scalar) / static_cast<double>(us_batched);
    RTP_LLM_LOG_INFO("[dispatch-bench] batch_size=%ld iterations=%d", batch_size, iterations);
    RTP_LLM_LOG_INFO(
        "[dispatch-bench] batched: %ld us total, %.2f us/iter", us_batched, (double)us_batched / iterations);
    RTP_LLM_LOG_INFO("[dispatch-bench] scalar:  %ld us total, %.2f us/iter", us_scalar, (double)us_scalar / iterations);
    RTP_LLM_LOG_INFO("[dispatch-bench] speedup: %.1fx", speedup);
}

TEST_F(MtpExecutorTest, SpecDecodeTokensMetadataPrepareSupportsUpTo16Columns) {
#if USING_CUDA
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    for (const int32_t tokens_per_batch : {1, 8, 11, kMaxSpecDecodeTokenColumns}) {
        SCOPED_TRACE(tokens_per_batch);
        const int64_t              batch_size   = 5;
        const int64_t              total_tokens = batch_size * tokens_per_batch;
        std::vector<torch::Tensor> token_columns;
        token_columns.reserve(tokens_per_batch);
        for (int32_t c = 0; c < tokens_per_batch; ++c) {
            std::vector<int32_t> vals(batch_size);
            for (int64_t b = 0; b < batch_size; ++b) {
                vals[b] = (c + 1) * 100 + static_cast<int32_t>(b);
            }
            token_columns.push_back(torch::tensor(vals, cuda_i32));
        }

        auto spec_tokens       = torch::empty({batch_size, tokens_per_batch}, cuda_i32);
        auto input_lengths     = torch::empty({batch_size}, cuda_i32);
        auto lm_output_indexes = torch::empty({total_tokens}, cuda_i32);
        invokeMtpSpecDecodeTokensMetadataPrepare(token_columns,
                                                 spec_tokens,
                                                 input_lengths,
                                                 lm_output_indexes,
                                                 tokens_per_batch,
                                                 at::cuda::getCurrentCUDAStream().stream());
        cudaDeviceSynchronize();

        auto expected_tokens  = torch::stack(token_columns, 1).contiguous().cpu();
        auto expected_lengths = torch::full({batch_size}, tokens_per_batch, torch::kInt32);
        auto expected_indexes = torch::arange(0, total_tokens, torch::kInt32);
        EXPECT_TRUE(torch::equal(spec_tokens.cpu(), expected_tokens));
        EXPECT_TRUE(torch::equal(input_lengths.cpu(), expected_lengths));
        EXPECT_TRUE(torch::equal(lm_output_indexes.cpu(), expected_indexes));
    }

    auto                       bad_col           = torch::zeros({2}, cuda_i32);
    auto                       spec_tokens       = torch::empty({2, kMaxSpecDecodeTokenColumns + 1}, cuda_i32);
    auto                       input_lengths     = torch::empty({2}, cuda_i32);
    auto                       lm_output_indexes = torch::empty({2 * (kMaxSpecDecodeTokenColumns + 1)}, cuda_i32);
    std::vector<torch::Tensor> too_many(kMaxSpecDecodeTokenColumns + 1, bad_col);
    EXPECT_THROW(invokeMtpSpecDecodeTokensMetadataPrepare(too_many,
                                                          spec_tokens,
                                                          input_lengths,
                                                          lm_output_indexes,
                                                          kMaxSpecDecodeTokenColumns + 1,
                                                          at::cuda::getCurrentCUDAStream().stream()),
                 std::runtime_error);
    EXPECT_THROW(invokeMtpSpecDecodeTokensMetadataPrepare(
                     {}, spec_tokens, input_lengths, lm_output_indexes, 0, at::cuda::getCurrentCUDAStream().stream()),
                 std::runtime_error);
#else
    GTEST_SKIP() << "Requires CUDA";
#endif
}

TEST_F(MtpExecutorTest, DraftModelDecodeUsesDecodeContinuationAfterFirstStep) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto run_case = [&](size_t propose_step, bool use_seed_graph) {
        SCOPED_TRACE(::testing::Message() << "propose_step=" << propose_step << " use_seed_graph=" << use_seed_graph);
        constexpr size_t batch_size = 2;
        constexpr size_t vocab_size = 4;

        MtpExecutorTestConfig test_config;
        test_config.gen_num_per_cycle   = propose_step;
        test_config.vocab_size_override = vocab_size;
        auto components                 = createMtpExecutorComponents(test_config);

        auto stream1 = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        auto stream2 = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {1, 2});

        auto sp1    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp1->tokens = torch::tensor({10, 11}, torch::kInt32).reshape({1, 2});
        stream1->setSPOutputBuffer(sp1);
        auto sp2    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp2->tokens = torch::tensor({20, 21}, torch::kInt32).reshape({1, 2});
        stream2->setSPOutputBuffer(sp2);

        if (!use_seed_graph) {
            components.executor->mtp_indexer_share_enabled_ = false;
        } else {
            components.executor->mtp_indexer_share_enabled_ = true;
            components.executor->mtp_indexer_topk_          = 2;
        }

        StreamGroups   stream_groups({stream1, stream2});
        GptModelInputs model_input;
        model_input.combo_tokens       = torch::tensor({11, 21}, cuda_i32);
        model_input.input_lengths      = torch::tensor({1, 1}, cuda_i32);
        model_input.sequence_lengths   = torch::tensor({5, 7}, cuda_i32);
        model_input.lm_output_indexes  = torch::tensor({0, 1}, cuda_i32);
        model_input.last_hidden_states = torch::zeros({static_cast<int64_t>(batch_size), 2}, torch::kFloat32).cuda();

        const size_t decode_steps = propose_step - 1;
        auto*        draft_model  = components.fake_draft_model.get();
        FakeModel*   seed_model   = nullptr;
        draft_model->setSkipInputCheck(true);
        components.fake_fast_topk_sampler->setSkipInputCheck(true);

        std::vector<GptModelOutputs>                draft_outputs;
        std::vector<spec::FastTopKSamplerOutput>    sampler_outputs;
        std::vector<int32_t>                        expected_tokens_row0 = {10, 11};
        std::vector<int32_t>                        expected_tokens_row1 = {20, 21};
        for (size_t step = 0; step < decode_steps; ++step) {
            auto out = createRandomGptModelOutputs(batch_size, vocab_size, 2);
            draft_outputs.push_back(out);

            spec::FastTopKSamplerOutput sout;
            const int32_t               tok0 = 100 + static_cast<int32_t>(step);
            const int32_t               tok1 = 200 + static_cast<int32_t>(step);
            expected_tokens_row0.push_back(tok0);
            expected_tokens_row1.push_back(tok1);
            sout.token_ids = torch::tensor({tok0, tok1}, cuda_i32).reshape({static_cast<int64_t>(batch_size), 1});
            sout.all_probs = torch::zeros({static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)},
                                          torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
            sampler_outputs.push_back(std::move(sout));
        }
        if (use_seed_graph) {
            auto seed  = std::make_unique<FakeModel>();
            seed_model = seed.get();
            seed_model->setSkipInputCheck(true);
            seed_model->setOutputs({draft_outputs.front()});
            components.executor->seed_decode_draft_model_ = std::move(seed);
            draft_model->setOutputs(std::vector<GptModelOutputs>(draft_outputs.begin() + 1, draft_outputs.end()));
        } else {
            draft_model->setOutputs(draft_outputs);
        }
        components.fake_fast_topk_sampler->setOutputs(sampler_outputs);

        components.executor->setDraftModel(std::move(components.fake_draft_model));
        components.executor->setFastTopKSampler(std::move(components.fake_fast_topk_sampler));

        std::vector<torch::Tensor> draft_probs_list;
        torch::Tensor              draft_token_ids_t;
        int64_t                    model_forward_us = 0;
        components.executor->draftModelDecode(
            model_input, stream_groups, draft_probs_list, draft_token_ids_t, model_forward_us);

        if (use_seed_graph) {
            ASSERT_NE(seed_model, nullptr);
            EXPECT_EQ(seed_model->callMethods(), (std::vector<std::string>{"forward"}));
            EXPECT_EQ(seed_model->decodeContinuationCount(), 0u);
            std::vector<std::string> expected_draft_calls{"forward"};
            for (size_t i = 2; i < decode_steps; ++i) {
                expected_draft_calls.push_back("forwardDecodeContinuation");
            }
            EXPECT_EQ(draft_model->callMethods(), expected_draft_calls);
            EXPECT_EQ(draft_model->decodeContinuationCount(), decode_steps - 2);
        } else {
            std::vector<std::string> expected_draft_calls{"forward"};
            for (size_t i = 1; i < decode_steps; ++i) {
                expected_draft_calls.push_back("forwardDecodeContinuation");
            }
            EXPECT_EQ(draft_model->callMethods(), expected_draft_calls);
            EXPECT_EQ(draft_model->decodeContinuationCount(), decode_steps - 1);
        }

        std::vector<int32_t> expected_combo = expected_tokens_row0;
        expected_combo.insert(expected_combo.end(), expected_tokens_row1.begin(), expected_tokens_row1.end());
        EXPECT_EQ(expected_combo, toVec<int32_t>(model_input.combo_tokens));
        EXPECT_EQ(std::vector<int32_t>(batch_size, static_cast<int32_t>(propose_step + 1)),
                  toVec<int32_t>(model_input.input_lengths));
    };

    run_case(4, false);
    run_case(4, true);
#if USING_CUDA
    run_case(10, false);
#endif
}

/** An incompatible processor fails its request; healthy requests must continue decoding. */
class IncompatibleMtpProcessor: public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }

    bool isStateful() const override {
        return true;
    }

    MtpProcessorCapability mtpCapability() const override {
        return {MtpProcessorMode::UNSUPPORTED, "test processor has no spec-verify support"};
    }
};

TEST_F(MtpExecutorTest, testErroredSpecLogitsStreamDoesNotAbortExecutor) {
    size_t propose_step = 1;
    size_t vocab_size   = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = propose_step;
    test_config.vocab_size_override = vocab_size;
    auto components                 = createMtpExecutorComponents(test_config);

    auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 0.0f, 1.0f}});
    StreamSpecUpdateInfo spec_update_info{
        stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->sampling_state_.logits_processors.push_back(std::make_shared<IncompatibleMtpProcessor>());
    stream->reportError(ErrorCode::INVALID_PARAMS, "grammar accept_token error: parser rejected token");

    auto target_input              = GptModelInputs{};
    auto target_output             = GptModelOutputs{};
    target_input.combo_tokens      = torch::tensor({2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({2}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({2}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({0, 1}, torch::kInt32);
    target_output.logits =
        torch::tensor({0.1f, 0.9f, 0.2f, 0.3f, 0.7f, 0.2f, 0.1f, 0.0f}).reshape({2, 4}).to(torch::kCUDA);
    target_output.all_hidden_states = torch::tensor({0.01f, 0.02f, 0.03f, 0.04f}).reshape({2, 2});

    auto next_draft_input               = GptModelInputs{};
    auto next_draft_output              = GptModelOutputs{};
    next_draft_input.combo_tokens       = torch::tensor({3, 2}, torch::kInt32);
    next_draft_input.input_lengths      = torch::tensor({2}, torch::kInt32);
    next_draft_input.prefix_lengths     = torch::tensor({2}, torch::kInt32);
    next_draft_input.lm_output_indexes  = torch::tensor({1}, torch::kInt32);
    next_draft_input.last_hidden_states = target_output.all_hidden_states;
    next_draft_output.logits            = torch::tensor({0.2f, 0.1f, 0.8f, 0.0f}).reshape({1, 4});
    next_draft_output.all_hidden_states = torch::tensor({0.21f, 0.22f, 0.23f, 0.24f}).reshape({2, 2});

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    components.fake_draft_model->setInputs({next_draft_input});
    components.fake_draft_model->setOutputs({next_draft_output});

    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    components.fake_fast_topk_sampler->setInputs({next_draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs({next_draft_sampler_output});

    auto target_sampler_output      = SamplerOutput{torch::tensor({1, 2}, torch::kInt32).reshape({2, 1})};
    target_sampler_output.all_probs = torch::tensor({0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f}).reshape({2, 4});
    components.fake_sampler->setInputs({SamplerInputs{target_output.logits.clone()}});
    components.fake_sampler->setOutputs({target_sampler_output});

    auto forced_accept_tokens                    = torch::tensor({{3, 2}}, torch::kInt32);
    auto speculative_sampler_output              = spec::SpeculativeSamplerOutput();
    speculative_sampler_output.accept_tokens_cpu = forced_accept_tokens;
    speculative_sampler_output.accept_tokens     = forced_accept_tokens.to(torch::kCUDA);
    speculative_sampler_output.accept_len_cpu    = torch::tensor({2}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    EXPECT_TRUE(status.ok());
    EXPECT_TRUE(stream->hasError());
}

class MtpCacheSnapshotCapacityTest: public MtpExecutorTest {
protected:
    CacheConfig makeCapacityConfig(bool second_linear = false) {
        auto linear = test::makeLinearSpec("linear", 32768, TYPE_FP16, 1, 1);
        auto full   = test::makeMhaSpec("full", 2048, TYPE_FP16, 1, 1);
        auto config = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, 16);
        if (second_linear) {
            auto other       = test::makeLinearSpec("other_linear", 65536, TYPE_FP16, 1, 1);
            config.layer_num = 3;
            config.fromGroupedSpecs({linear, other, full},
                                    {{0}, {1}, {2}},
                                    {CacheGroupType::LINEAR, CacheGroupType::LINEAR, CacheGroupType::FULL},
                                    {"linear", "other_linear", "full"});
        } else {
            config.layer_num = 2;
            config.fromGroupedSpecs(
                {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
        }
        config.seq_size_per_block = 2048;
        config.finalizeBlockNums(16, RuntimeConfig{});
        return config;
    }

    GenerateStreamPtr
    makeCapacityStream(const CacheConfig& config, int seq_length, const std::vector<size_t>& capacities) {
        ModelConfig model_config;
        model_config.max_seq_len                  = 131080;
        model_config.vocab_size                   = 4;
        model_config.num_layers                   = config.layer_num;
        model_config.attn_config.tokens_per_block = config.seq_size_per_block;
        // No pool allocation is needed to exercise the production guard.
        // An empty manager also keeps these synthetic logical rows from
        // being returned to a real pool at teardown; all IDs are null.
        auto stream = createContextStream(model_config, RuntimeConfig{}, ResourceContext{}, {0});
        stream->getCompleteTokenIds()->setSeqLength(seq_length);
        auto& resource = stream->kvCacheMutable();
        resource.initGroups(config.topologyPtr());
        for (size_t group_id = 0; group_id < config.groups().size(); ++group_id) {
            resource.setBatchBlocks(
                0, config.groups()[group_id].tag, BlockIndicesType(capacities.at(group_id), NULL_BLOCK_IDX));
        }
        return stream;
    }
};

TEST_F(MtpCacheSnapshotCapacityTest, UsesGroupSpanAndAcceptsExactEffectiveCapacity) {
    auto config = makeCapacityConfig();
    auto types  = test::publishedGroupTypes(config.topology());
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6});
    ASSERT_EQ(config.seq_size_per_block, 2048);
    ASSERT_EQ(config.group("linear").seqSizePerBlock(), 32768);
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 6, 4));

    stream->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(5, NULL_BLOCK_IDX));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, UsesCanonicalTopologyOrderForCapacityChecks) {
    auto config = makeCapacityConfig();
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6});
    EXPECT_EQ(config.groupTags(), (std::vector<std::string>{"full", "linear"}));
    const std::vector<CacheGroupType> types{CacheGroupType::FULL, CacheGroupType::LINEAR};
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 6, 4));
    stream->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(5, NULL_BLOCK_IDX));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, ChecksBothTableWidthsIndependently) {
    auto config = makeCapacityConfig();
    auto types  = test::publishedGroupTypes(config.topology());
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6});
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 5, 6, 4));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 5, 4));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, BatchPaddingDoesNotExtendShortRequestsRow) {
    auto config    = makeCapacityConfig();
    auto types     = test::publishedGroupTypes(config.topology());
    auto short_row = makeCapacityStream(config, /*seq_length=*/65537, {1, 5});
    auto long_row  = makeCapacityStream(config, /*seq_length=*/65537, {1, 64});
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({long_row}, config, types, 64, 64, 4));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({short_row, long_row}, config, types, 64, 64, 4));
    short_row->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(6, NULL_BLOCK_IDX));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({short_row, long_row}, config, types, 64, 64, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, ChecksEachLinearGroupsOwnSpanAndRow) {
    auto config = makeCapacityConfig(/*second_linear=*/true);
    auto types  = test::publishedGroupTypes(config.topology());
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 6, 5});
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 6, 4));
    stream->kvCacheMutable().setBatchBlocks(0, "other_linear", BlockIndicesType(4, NULL_BLOCK_IDX));
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 6, 6, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, PendingCommitUsesPublishedBoundAndRequiresIt) {
    auto config = makeCapacityConfig();
    auto types  = test::publishedGroupTypes(config.topology());
    auto stream = makeCapacityStream(config, /*seq_length=*/32768, {1, 4});
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 5, 5, 4));

    GenerateStream::MtpAsyncDeviceState state;
    state.next_seq_len_upper_bound = 32769;
    stream->setMtpAsyncDeviceState(state);
    stream->incPendingAsyncBookkeeping();
    auto release_pending =
        std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
    // Host length still fits four slots, but the device-side sequence may
    // already have crossed the checkpoint boundary and needs a fifth.
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 5, 5, 4));
    stream->kvCacheMutable().setBatchBlocks(0, "linear", BlockIndicesType(5, NULL_BLOCK_IDX));
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 5, 5, 4));
    state.next_seq_len_upper_bound = -1;
    stream->setMtpAsyncDeviceState(state);
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 5, 5, 4));
}

TEST_F(MtpCacheSnapshotCapacityTest, FullAndReplayGroupsNeedNoProposalReserve) {
    auto config = makeCapacityConfig();
    auto stream = makeCapacityStream(config, /*seq_length=*/65537, {1, 1});
    auto types  = test::publishedGroupTypes(config.topology());
    EXPECT_FALSE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 1, 1, 4));
    // dispatchDecodeAsync masks replay groups to FULL before checking capacity:
    // their canonical row contains no per-proposal state slots.
    const auto linear_group_id     = static_cast<int>(config.topology().groupIdForTag("linear"));
    config.linear_replay.group_ids = {linear_group_id};
    types[linear_group_id]         = CacheGroupType::FULL;
    EXPECT_TRUE(MtpExecutor::hasLinearCacheSnapshotCapacity({stream}, config, types, 1, 1, 4));
}

TEST_F(MtpExecutorTest, ExpandDecodeTargetVerifyPositionIdsHandlesMropeCudaCpuAndAlreadyExpanded) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle      = 4;
    test_config.position_id_len_factor = 3;
    auto components                    = createMtpExecutorComponents(test_config);
    auto* executor                     = components.executor.get();
    auto* processor                    = executor->batch_stream_processor_.get();

    const int64_t batch_size   = 2;
    const int64_t verify_width = 5;
    const int64_t factor       = 3;
    const auto    cuda_i32     = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    // 1. CUDA [B * 3] anchor positions expand to [B * 5 * 3] with +0..+4 offsets per axis.
    GptModelInputs cuda_input;
    cuda_input.combo_position_ids = torch::tensor({10, 20, 30, 100, 205, 310}, cuda_i32);
    processor->expandDecodeTargetVerifyPositionIds(cuda_input, batch_size);

    auto expected = torch::tensor(
        {
            10,  20,  30,  11,  21,  31,  12,  22,  32,  13,  23,  33,  14,  24,  34,
            100, 205, 310, 101, 206, 311, 102, 207, 312, 103, 208, 313, 104, 209, 314,
        },
        torch::kInt32);
    EXPECT_TRUE(cuda_input.combo_position_ids.is_cuda());
    EXPECT_EQ(cuda_input.combo_position_ids.numel(), batch_size * verify_width * factor);
    EXPECT_TRUE(torch::equal(cuda_input.combo_position_ids.cpu(), expected));

    // 2. Calling again with already-expanded [B * 5 * 3] leaves positions unchanged.
    processor->expandDecodeTargetVerifyPositionIds(cuda_input, batch_size);
    EXPECT_TRUE(torch::equal(cuda_input.combo_position_ids.cpu(), expected));

    // 3. Pinned/host CPU [B * 3] anchor positions expand to pinned CPU [B * 5 * 3].
    GptModelInputs cpu_input;
    cpu_input.combo_position_ids = torch::tensor({10, 20, 30, 100, 205, 310}, torch::kInt32);
    processor->expandDecodeTargetVerifyPositionIds(cpu_input, batch_size);
    EXPECT_FALSE(cpu_input.combo_position_ids.is_cuda());
    EXPECT_TRUE(cpu_input.combo_position_ids.is_pinned());
    EXPECT_TRUE(torch::equal(cpu_input.combo_position_ids, expected));

    // 4. End-to-end launchTargetVerifyPrepareAsync forwarding check when async prepare is enabled.
    if (executor->useAsyncPrepare()) {
        torch::Tensor prepared_positions;
        components.fake_target_model->setInputObserver(
            [&](const GptModelInputs& prepared) { prepared_positions = prepared.combo_position_ids; });
        executor->setTargetModel(std::move(components.fake_target_model));

        GptModelInputs async_input;
        async_input.combo_tokens       = torch::zeros({batch_size}, cuda_i32);
        async_input.input_lengths      = torch::ones({batch_size}, cuda_i32);
        async_input.sequence_lengths   = torch::tensor({10, 100}, cuda_i32);
        async_input.prefix_lengths     = async_input.sequence_lengths;
        async_input.combo_position_ids = torch::tensor({10, 20, 30, 100, 205, 310}, cuda_i32);
        executor->launchTargetVerifyPrepareAsync(async_input, batch_size);
        executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
        ASSERT_TRUE(prepared_positions.defined());
        EXPECT_TRUE(torch::equal(prepared_positions.cpu(), expected));
    }
}

TEST_F(MtpExecutorTest, MaybeQuantizeDraftLmHeadRowwiseFp8PreservesSourceAndQuantizesAlignedBf16) {
#if USING_CUDA && defined(ENABLE_FP8)
    auto source    = std::make_shared<DenseWeights>();
    source->kernel = torch::randn({32, 64}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
    source->bias   = torch::zeros({32}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));

    auto quantized = MtpExecutor::maybeQuantizeDraftLmHeadRowwiseFp8(source);
    ASSERT_NE(quantized, nullptr);
    EXPECT_NE(quantized.get(), source.get());
    EXPECT_EQ(source->kernel.scalar_type(), torch::kBFloat16);
    EXPECT_FALSE(source->scales.defined());

    EXPECT_EQ(quantized->kernel.scalar_type(), torch::kFloat8_e4m3fn);
    EXPECT_EQ(quantized->kernel.sizes(), (torch::IntArrayRef{32, 64}));
    EXPECT_TRUE(quantized->scales.defined());
    EXPECT_EQ(quantized->scales.scalar_type(), torch::kFloat32);
    EXPECT_EQ(quantized->scales.sizes(), (torch::IntArrayRef{1, 32}));
    EXPECT_EQ(quantized->bias.data_ptr(), source->bias.data_ptr());

    // Verify shared helper produces equivalent quantization.
    auto shared_quantized = maybeQuantizeLmHeadRowwiseFp8(source);
    ASSERT_NE(shared_quantized, nullptr);
    EXPECT_EQ(shared_quantized->kernel.scalar_type(), torch::kFloat8_e4m3fn);
    EXPECT_TRUE(torch::equal(shared_quantized->scales, quantized->scales));

    // Verify per-row dequantization stays close to source BF16 weights.
    auto dequant = quantized->kernel.to(torch::kFloat32) * quantized->scales.t();
    EXPECT_LT((dequant - source->kernel.to(torch::kFloat32)).abs().max().item<float>(), 0.15f);

    // Unaligned shape must leave the original descriptor untouched.
    auto unaligned    = std::make_shared<DenseWeights>();
    unaligned->kernel = torch::randn({30, 64}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
    EXPECT_EQ(MtpExecutor::maybeQuantizeDraftLmHeadRowwiseFp8(unaligned).get(), unaligned.get());
    EXPECT_EQ(maybeQuantizeLmHeadRowwiseFp8(unaligned).get(), unaligned.get());
#else
    GTEST_SKIP() << "Requires CUDA with ENABLE_FP8";
#endif
}

TEST_F(MtpExecutorTest, TargetLmHeadRowwiseFp8QuantizationMatrix) {
#if USING_CUDA && defined(ENABLE_FP8)
    const auto orig_factory = MtpExecutor::test_target_model_factory;
    struct FactoryReset {
        MtpExecutor::ModelFactory saved;
        ~FactoryReset() {
            MtpExecutor::test_target_model_factory = std::move(saved);
        }
    } guard{orig_factory};

    const auto opts    = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    auto       orig_lm = std::make_shared<DenseWeights>();
    orig_lm->kernel    = torch::randn({32, 64}, opts);
    orig_lm->bias      = torch::zeros({32}, opts);

    struct CaseSpec {
        bool     quantize_flag;
        bool     enable_fp32;
        RoleType role_type;
        bool     expect_quantized;
    };
    const std::vector<CaseSpec> cases = {
        {true, false, RoleType::PDFUSION, true},
        {true, false, RoleType::DECODE, true},
        {false, false, RoleType::PDFUSION, false},
        {true, true, RoleType::PDFUSION, false},
        {true, false, RoleType::PREFILL, false},
    };

    for (const auto& c : cases) {
        CustomConfig               custom;
        ModelConfig                model_config;
        RuntimeConfig              runtime_config;
        KVCacheConfig              kv_cache_config;
        SpeculativeExecutionConfig sp_config;
        custom.role_type        = c.role_type;
        model_config.vocab_size = 32;
        model_config.num_layers = 1;
        sp_config.type          = SP_TYPE_MTP;
        sp_config.gen_num_per_cycle = 1;

        EngineInitParams params = createEngineInitParams(custom, model_config, runtime_config, kv_cache_config);
        params.sp_config                            = sp_config;
        params.pd_sep_config.role_type              = c.role_type;
        params.parallelism_config.role_type         = c.role_type;
        params.model_config_.vocab_size             = 32;
        params.model_config_.hidden_size            = 64;
        params.model_config_.quantize_lm_head_fp8   = c.quantize_flag;
        params.model_config_.enable_fp32_lm_head    = c.enable_fp32;
        params.gpt_weights.lm_head                  = orig_lm;

        ModelConfig score_cache_model_config   = params.model_config_;
        ModelConfig propose_cache_model_config = params.model_config_;
        setDefaultMhaKVCacheSpecDescs(score_cache_model_config);
        setDefaultMhaKVCacheSpecDescs(propose_cache_model_config);
        KVCacheConfig test_kv_cache_config;
        test_kv_cache_config.test_block_num            = 10;
        test_kv_cache_config.seq_size_per_block        = 2;
        test_kv_cache_config.kernel_seq_size_per_block = 2;
        auto configure_cache_model                     = [](ModelConfig& cm) {
            cm.data_type                           = rtp_llm::TYPE_INT8;
            cm.attn_config.kv_head_num             = 128;
            cm.attn_config.size_per_head           = 256;
            cm.attn_config.tokens_per_block        = 2;
            cm.attn_config.kernel_tokens_per_block = 2;
            cm.attn_config.kv_cache_dtype          = KvCacheDataType::BASE;
        };
        configure_cache_model(score_cache_model_config);
        configure_cache_model(propose_cache_model_config);
        auto cache_sp_config              = sp_config;
        cache_sp_config.gen_num_per_cycle = 1;
        auto cache_config                 = CacheConfigCreator::createConfig(score_cache_model_config,
                                                             params.parallelism_config,
                                                             test_kv_cache_config,
                                                             cache_sp_config,
                                                             &propose_cache_model_config,
                                                             /*is_mtp=*/true,
                                                             /*is_eagle=*/false);
        cache_config.finalizeBlockNums(10, params.runtime_config);
        auto cache_manager = std::make_shared<KVCacheManager>(cache_config);
        ASSERT_TRUE(cache_manager->init());

        auto mtp_model_params   = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        auto mtp_params         = std::make_unique<EngineInitParams>(params);
        mtp_params->py_sp_model = py::none();
        mtp_model_params->push_back(std::move(mtp_params));
        auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
            sp_config.type, sp_config.gen_num_per_cycle, std::move(mtp_model_params));

        std::shared_ptr<const DenseWeights> observed_lm_head;
        bool                                observed_emit_bf16_logits = true;
        MtpExecutor::test_target_model_factory = [&](const GptModelInitParams& init_params) {
            observed_lm_head          = init_params.weights.lm_head;
            observed_emit_bf16_logits = init_params.emit_bf16_logits;
            return std::make_unique<FakeModel>(init_params);
        };

        MtpExecutor executor(params, propose_params, cache_manager);
        ASSERT_NE(observed_lm_head, nullptr);
        EXPECT_FALSE(observed_emit_bf16_logits);
        EXPECT_EQ(orig_lm->kernel.scalar_type(), torch::kBFloat16);
        EXPECT_FALSE(orig_lm->scales.defined());

        if (c.expect_quantized) {
            EXPECT_NE(observed_lm_head.get(), orig_lm.get());
            EXPECT_EQ(observed_lm_head->kernel.scalar_type(), torch::kFloat8_e4m3fn);
            EXPECT_TRUE(observed_lm_head->scales.defined());
            EXPECT_EQ(observed_lm_head->scales.sizes(), (torch::IntArrayRef{1, 32}));
            EXPECT_EQ(observed_lm_head->bias.data_ptr(), orig_lm->bias.data_ptr());
        } else {
            EXPECT_EQ(observed_lm_head.get(), orig_lm.get());
        }
    }
#else
    GTEST_SKIP() << "Requires CUDA with ENABLE_FP8";
#endif
}

TEST_F(MtpExecutorTest, StageDraftPrefillPrepareSkipsCompactAndDecodeStepUnwindJoinsRunners) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    autil::EnvGuard device_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "0");

    auto  components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* executor   = components.executor.get();
    ASSERT_EQ(executor->batch_stream_processor_->draftInputLayout(), mtp::DraftInputLayout::COMPACT);

    const auto     cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.combo_tokens     = torch::zeros({1}, cuda_i32);
    input.input_lengths    = torch::ones({1}, cuda_i32);
    input.prefix_lengths   = torch::ones({1}, cuda_i32);
    input.sequence_lengths = torch::full({1}, 2, cuda_i32);

    EXPECT_FALSE(executor->stageDraftPrefillPrepareAsync(input, false).valid);
    EXPECT_FALSE(executor->stageDraftPrefillPrepareAsync(input, true).valid);

    // Prepare a decode stream and make target forward fail after DecodePrepareRunnersGuard is active.
    auto stream = createDecodeStream(components.model_config,
                                     components.runtime_config,
                                     components.resource_context,
                                     {0, 1, 2},
                                     StreamSpecUpdateInfo{torch::tensor({{3}}, torch::kInt32),
                                                          1,
                                                          torch::tensor({2}, torch::kInt32),
                                                          torch::ones({1, 2}),
                                                          torch::ones({1, 4})});
    components.fake_draft_model->setOutputs({GptModelOutputs{torch::zeros({1, 4}, cuda_i32.dtype(torch::kFloat32))}});
    // Empty target outputs throws in decodeStep after target_verify / draft_prefill async tasks can be live.
    components.fake_target_model->setOutputs({});
    executor->setDraftModel(std::move(components.fake_draft_model));
    executor->setTargetModel(std::move(components.fake_target_model));

    std::atomic<bool> target_joined{false};
    std::atomic<bool> draft_joined{false};
    executor->target_verify_prepare_runner_.launch([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        target_joined.store(true, std::memory_order_release);
    });
    executor->draft_prefill_prepare_runner_.launch([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        draft_joined.store(true, std::memory_order_release);
    });
    executor->draft_prefill_prepare_forked_ = true;

    MtpMetricsCollector metrics_collector;
    EXPECT_ANY_THROW((void)executor->decodeStep(std::list<GenerateStreamPtr>{stream}, metrics_collector));
    EXPECT_TRUE(target_joined.load(std::memory_order_acquire));
    EXPECT_TRUE(draft_joined.load(std::memory_order_acquire));
    EXPECT_FALSE(executor->draft_prefill_prepare_forked_);
}

TEST_F(MtpExecutorTest, MaybeQuantizeDraftLmHeadW4a8Mxfp4HandlesFallbackAndPreconditions) {
    EXPECT_EQ(MtpExecutor::maybeQuantizeDraftLmHeadW4a8Mxfp4(nullptr), nullptr);
#if USING_CUDA
    auto unaligned    = std::make_shared<DenseWeights>();
    unaligned->kernel = torch::randn({32, 256}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
    EXPECT_EQ(MtpExecutor::maybeQuantizeDraftLmHeadW4a8Mxfp4(unaligned).get(), unaligned.get());

    auto source    = std::make_shared<DenseWeights>();
    source->kernel = torch::randn({32, 512}, torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA));
    auto res       = MtpExecutor::maybeQuantizeDraftLmHeadW4a8Mxfp4(source);
    ASSERT_NE(res, nullptr);
    if (res.get() != source.get()) {
        EXPECT_EQ(res->kernel.scalar_type(), torch::kInt8);
        EXPECT_EQ(res->kernel.sizes(), (torch::IntArrayRef{32, 256}));
        EXPECT_TRUE(res->scales.defined());
        EXPECT_EQ(res->scales.scalar_type(), torch::kInt32);
    }
#endif
}

TEST_F(MtpExecutorTest, StageAndConsumeAcceptLenMetricsReusesPinnedBufferAndSumsBuckets) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 4;
    auto components               = createMtpExecutorComponents(test_config);
    auto& executor                = *components.executor;

    // 1. CPU fallback preserves priority sums without GPU staging.
    {
        torch::Event unused_event = cuda_graph::makeGraphEvent();
        auto         cpu_len      = torch::tensor({3, 1}, torch::kInt32);
        executor.stageAcceptLenMetrics(cpu_len, unused_event, 2, {10, 20});
        const auto snap = executor.consumePendingAcceptLenMetrics();
        EXPECT_TRUE(snap.valid);
        EXPECT_EQ(snap.total_accept_len, 4);
        EXPECT_EQ(snap.total_stream_num, 2);
        EXPECT_EQ(snap.total_propose_token_num, 8);
        EXPECT_EQ(snap.accept_len_by_priority.at(10), 3);
        EXPECT_EQ(snap.accept_len_by_priority.at(20), 1);
    }

#if USING_CUDA
    // 2. CUDA int32 stage -> consume -> grow -> reuse event & pinned staging buffer.
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    {
        torch::Event ready_event = cuda_graph::makeGraphEvent();
        auto         len1        = torch::tensor({2, 4}, cuda_i32);
        ready_event.record(cuda_graph::graphGetCurrentStream());
        executor.stageAcceptLenMetrics(len1, ready_event, 2, {10, 20});
        ASSERT_TRUE(executor.metrics_accept_len_pinned_buf_.defined());
        EXPECT_TRUE(executor.metrics_accept_len_pinned_buf_.is_pinned());
        auto* first_event_ptr = executor.metrics_accept_len_ready_event_.get();
        ASSERT_NE(first_event_ptr, nullptr);

        const auto snap1 = executor.consumePendingAcceptLenMetrics();
        EXPECT_TRUE(snap1.valid);
        EXPECT_EQ(snap1.total_accept_len, 6);
        EXPECT_EQ(snap1.accept_len_by_priority.at(10), 2);
        EXPECT_EQ(snap1.accept_len_by_priority.at(20), 4);

        auto len2 = torch::tensor({1, 3, 2}, cuda_i32);
        ready_event.record(cuda_graph::graphGetCurrentStream());
        executor.stageAcceptLenMetrics(len2, ready_event, 3, {5, 10, 5});
        EXPECT_EQ(executor.metrics_accept_len_ready_event_.get(), first_event_ptr);
        const auto snap2 = executor.consumePendingAcceptLenMetrics();
        EXPECT_TRUE(snap2.valid);
        EXPECT_EQ(snap2.total_accept_len, 6);
        EXPECT_EQ(snap2.total_stream_num, 3);
        EXPECT_EQ(snap2.total_propose_token_num, 12);
        EXPECT_EQ(snap2.accept_len_by_priority.at(5), 3);
        EXPECT_EQ(snap2.accept_len_by_priority.at(10), 3);
    }
#endif
}

TEST_F(MtpExecutorTest, GatherSpeculativeSamplingParamsPinsForceAcceptAndPrefillStagesLastColumn) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 1;
    auto components               = createMtpExecutorComponents(test_config);
    auto& executor                = *components.executor;

    auto stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});
    const auto sampling_params = MtpExecutor::gatherSpeculativeSamplingParams({stream});
    EXPECT_TRUE(sampling_params.do_sample.is_pinned());
    EXPECT_TRUE(sampling_params.force_accept.is_pinned());

#if USING_CUDA
    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_bool = torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA);

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);
    GptModelOutputs target_output;
    target_output.logits            = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}).reshape({1, 4});
    target_output.all_hidden_states = torch::zeros({4, 2});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    GptModelInputs draft_input;
    draft_input.combo_tokens       = torch::tensor({1, 2, 3, 2}, torch::kInt32);
    draft_input.input_lengths      = torch::tensor({4}, torch::kInt32);
    draft_input.prefix_lengths     = torch::tensor({0}, torch::kInt32);
    draft_input.lm_output_indexes  = torch::tensor({3}, torch::kInt32);
    draft_input.last_hidden_states = target_output.all_hidden_states;
    GptModelOutputs draft_output;
    draft_output.logits            = torch::tensor({0.5f, 0.6f, 0.7f, 0.8f}).reshape({1, 4});
    draft_output.all_hidden_states = torch::zeros({4, 2});
    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});

    SamplerOutput sampler_output;
    // Simulate full [B, seq_len] CUDA output where only column seq_len-1 (=2) is consumed.
    sampler_output.token_ids = torch::tensor({{0, 1, 2, 3, 2}}, cuda_i32);
    sampler_output.success   = torch::tensor({true}, cuda_bool);
    components.fake_sampler->setInputs({SamplerInputs{target_output.logits}});
    components.fake_sampler->setOutputs({sampler_output});

    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {spec::FastTopKSamplerOutput{torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}),
                                     torch::tensor({1}, torch::kInt32).reshape({1, 1})}});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    ASSERT_TRUE(executor.prefill_token_ids_pinned_buf_.defined());
    EXPECT_TRUE(executor.prefill_token_ids_pinned_buf_.is_pinned());
    ASSERT_TRUE(executor.prefill_success_pinned_buf_.defined());
    EXPECT_TRUE(executor.prefill_success_pinned_buf_.is_pinned());
    checkOutput(stream, {0, 1, 2, 3, 2}, {2, 1}, {0.0, 0.0, 1.0, 0.0}, {});
#endif
}

#if USING_CUDA
namespace {

struct MtpTestCudaStreamGate {
    torch::Stream           stream;
    std::mutex              mutex;
    std::condition_variable cv;
    bool                    entered{false};
    bool                    released{false};
    std::atomic<bool>       timed_out{false};

    explicit MtpTestCudaStreamGate(const torch::Stream& s): stream(s) {
        const auto error = cudaLaunchHostFunc(
            cuda_graph::toGraphStream(stream).stream(),
            [](void* arg) {
                auto&                        gate = *static_cast<MtpTestCudaStreamGate*>(arg);
                std::unique_lock<std::mutex> lock(gate.mutex);
                gate.entered = true;
                gate.cv.notify_all();
                gate.timed_out = !gate.cv.wait_for(lock, std::chrono::seconds(10), [&] { return gate.released; });
            },
            this);
        TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
    }

    ~MtpTestCudaStreamGate() {
        release();
        stream.synchronize();
    }

    bool waitUntilEntered() {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(5), [&] { return entered; });
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex);
        released = true;
        cv.notify_all();
    }

    bool timedOut() const {
        return timed_out.load();
    }
};

class GatedPrefillDraftModel: public ModelBase {
public:
    GatedPrefillDraftModel(GptModelOutputs                        output,
                           std::shared_ptr<MtpTestCudaStreamGate>* gate_slot,
                           std::promise<void>                      entered):
        output_(std::move(output)), gate_slot_(gate_slot), entered_(std::move(entered)) {}

    GptModelOutputs forward(const GptModelInputs& inputs) override {
        (void)inputs;
        *gate_slot_ = std::make_shared<MtpTestCudaStreamGate>(cuda_graph::graphGetCurrentStream());
        entered_.set_value();
        return output_;
    }

private:
    GptModelOutputs                         output_;
    std::shared_ptr<MtpTestCudaStreamGate>* gate_slot_;
    std::promise<void>                      entered_;
};

}  // namespace

TEST_F(MtpExecutorTest, PreReserveEliminatesBlockBoundaryBookkeepingStallsOnHybridCache) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "1");
    autil::EnvGuard drop_sync("RTP_LLM_DROP_BROAD_SYNC", "1");
    autil::EnvGuard device_input("RTP_LLM_DEVICE_INPUT", "1");
    autil::EnvGuard async_dev("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1");

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    for (const int block_size : {16, 4}) {
        SCOPED_TRACE(block_size);
        auto cache_config = test::makeSimpleHybridMhaCacheConfig(4, 64, block_size, DataType::TYPE_FP16, 2);
        auto draft_full   = test::makeMhaSpec("full1", block_size, DataType::TYPE_FP16, 1, 1);
        auto draft_config = test::makeSingleLayerCacheConfig(draft_full, CacheGroupType::FULL, 64);
        cache_config.mtp_sub_configs.push_back(cache_config.mergeMTPModule(draft_config, 0, cache_config.layer_num));
        cache_config.finalizeBlockNums(64, RuntimeConfig{});
        MtpExecutorTestConfig test_config;
        test_config.sp_type           = SP_TYPE_MTP;
        test_config.gen_num_per_cycle = 4;
        auto components               = createMtpExecutorComponents(test_config, &cache_config);
        components.model_config.max_seq_len                = 2048;
        components.model_config.special_tokens.eos_token_id = 0;

        auto& executor                       = *components.executor;
        components.resource_context.cache_manager = executor.cache_manager_;
        executor.is_linear_attention_model_  = true;
        executor.force_device_input_for_test_ = true;

        std::vector<int> prompt_tokens(9, 1);
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, prompt_tokens);
        stream->generateConfig()->max_new_tokens = 64;
        stream->setReserveStep(5);
        auto sp_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buffer->tokens = torch::zeros({1, 5}, torch::kInt32);
        stream->setSPOutputBuffer(sp_buffer);
        ASSERT_TRUE(stream->initKVBlock().ok());
        stream->reportEvent(StreamEvents::CanRun);
        ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
        stream->setIsContextStream(false);

        const auto& groups     = cache_config.topology().groups();
        const int64_t num_g    = static_cast<int64_t>(groups.size());
        auto build_host_tables = [&](torch::Tensor& phys_gpu, torch::Tensor& kern_gpu) {
            int64_t max_pw = 0;
            int64_t max_kw = 0;
            for (const auto& g : groups) {
                max_pw = std::max<int64_t>(max_pw, stream->kvCache().blocks(0, g.tag).size());
                max_kw = std::max<int64_t>(max_kw, stream->kvCache().kernelBlocks(0, g.tag).size());
            }
            auto phys_cpu = torch::zeros({num_g, 1, max_pw}, torch::kInt32);
            auto kern_cpu = torch::zeros({num_g, 1, max_kw}, torch::kInt32);
            for (int64_t gi = 0; gi < num_g; ++gi) {
                const auto& pb = stream->kvCache().blocks(0, groups[gi].tag);
                const auto& kb = stream->kvCache().kernelBlocks(0, groups[gi].tag);
                for (size_t c = 0; c < pb.size(); ++c) {
                    phys_cpu[gi][0][static_cast<int64_t>(c)] = pb[c];
                }
                for (size_t c = 0; c < kb.size(); ++c) {
                    kern_cpu[gi][0][static_cast<int64_t>(c)] = kb[c];
                }
            }
            phys_gpu = phys_cpu.to(cuda_i32);
            kern_gpu = kern_cpu.to(cuda_i32);
        };

        torch::Tensor kv_block_id;
        torch::Tensor kv_kernel_block_id;
        build_host_tables(kv_block_id, kv_kernel_block_id);

        const auto&                    gate_stream = cuda_graph::graphGetStreamFromPool(false);
        // Step 0 warms CUDA kernels and CUDACachingAllocator before arming CudaStreamGate.
        const std::vector<int32_t>     accept_steps{1, 2, 4, 3, 4, 4, 4, 3};
        const int64_t                  vocab_size  = static_cast<int64_t>(components.model_config.vocab_size);
        const int64_t                  hidden_size = static_cast<int64_t>(components.model_config.hidden_size);

        for (size_t step = 0; step < accept_steps.size(); ++step) {
            SCOPED_TRACE(step);
            const bool    use_gate    = step > 0;
            const int32_t accept_step = accept_steps[step];
            spec::SpeculativeSamplerOutput spec_decode_output;
            spec_decode_output.accept_len    = torch::tensor({accept_step}, cuda_i32);
            spec_decode_output.accept_tokens = torch::ones({1, 5}, cuda_i32);
            spec_decode_output.accept_len_cpu =
                torch::tensor({accept_step}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
            spec_decode_output.accept_tokens_cpu =
                torch::ones({1, 5}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));

            MergedOutput draft_prefill_output;
            draft_prefill_output.sampler_output.token_ids = torch::ones({1, 4}, cuda_i32);
            draft_prefill_output.sampler_output.all_probs = torch::zeros({1, 4, vocab_size}, cuda_f32);
            draft_prefill_output.model_output.all_hidden_states = torch::zeros({5, hidden_size}, cuda_f32);

            std::unique_ptr<MtpTestCudaStreamGate> gate;
            auto rejection_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            if (use_gate) {
                gate = std::make_unique<MtpTestCudaStreamGate>(gate_stream);
                ASSERT_TRUE(gate->waitUntilEntered());
                rejection_event->record(gate_stream);
                spec_decode_output.transfer_done_event->record(gate_stream);
            } else {
                rejection_event->record(cuda_graph::graphGetCurrentStream());
                spec_decode_output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
            }
            auto draft_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            draft_event->record(cuda_graph::graphGetCurrentStream());

            ASSERT_TRUE(executor
                            .dispatchDecodeAsync(StreamGroups({stream}),
                                                 spec_decode_output,
                                                 torch::Tensor(),
                                                 kv_block_id,
                                                 kv_kernel_block_id,
                                                 std::move(draft_prefill_output),
                                                 rejection_event,
                                                 draft_event)
                            .ok());

            if (use_gate) {
                EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
                EXPECT_TRUE(stream->hasMtpCacheSnapshot());
                EXPECT_EQ(stream->streamCacheResource().singleBatchNeedBlocks(
                              stream->getMtpAsyncDeviceState().next_seq_len_upper_bound,
                              static_cast<int>(stream->reserveStep())),
                          0);
                EXPECT_TRUE(stream->prepareMtpCacheForNextStep());

                auto move_future = std::async(std::launch::async, [&]() { return stream->moveToNext(); });
                ASSERT_EQ(move_future.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
                EXPECT_EQ(move_future.get(), StreamState::RUNNING);
                EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
                EXPECT_TRUE(stream->hasMtpCacheSnapshot());

                gate->release();
            }
            executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
            cuda_graph::graphDeviceSynchronize();
            if (use_gate) {
                EXPECT_FALSE(gate->timedOut());
            }
            EXPECT_FALSE(stream->hasPendingAsyncBookkeeping());
            ASSERT_TRUE(stream->hasMtpCacheSnapshot());

            const auto next_state = stream->getMtpAsyncDeviceState();
            for (int64_t gi = 0; gi < num_g; ++gi) {
                const auto& expected_p = stream->kvCache().blocks(0, groups[gi].tag);
                const auto& expected_k = stream->kvCache().kernelBlocks(0, groups[gi].tag);
                const auto  actual_p   = toVec<int32_t>(
                    next_state.next_kv_cache_block_id_gpu[gi][0].narrow(0, 0, static_cast<int64_t>(expected_p.size())));
                const auto  actual_k   = toVec<int32_t>(
                    next_state.next_kv_cache_kernel_block_id_gpu[gi][0].narrow(
                        0, 0, static_cast<int64_t>(expected_k.size())));
                EXPECT_EQ(expected_p, actual_p);
                EXPECT_EQ(expected_k, actual_k);
            }
            kv_block_id        = next_state.next_kv_cache_block_id_gpu;
            kv_kernel_block_id = next_state.next_kv_cache_kernel_block_id_gpu;
        }
    }
}

TEST_F(MtpExecutorTest, PrefillOverlapsTargetD2HAndAvoidsBlockingOnDraftForward) {
    autil::EnvGuard device_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1");

    MtpExecutorTestConfig test_config;
    test_config.sp_type           = SP_TYPE_MTP;
    test_config.gen_num_per_cycle = 1;
    auto components               = createMtpExecutorComponents(test_config);
    auto& executor                = *components.executor;
    executor.process({});

    const auto cuda_i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_bool = torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA);
    const auto cuda_f32  = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    GenerateStreamPtr stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3});
    stream->generateConfig()->max_new_tokens = 8;

    GptModelInputs target_input;
    target_input.combo_tokens      = torch::tensor({0, 1, 2, 3}, torch::kInt32);
    target_input.input_lengths     = torch::tensor({4}, torch::kInt32);
    target_input.prefix_lengths    = torch::tensor({0}, torch::kInt32);
    target_input.lm_output_indexes = torch::tensor({3}, torch::kInt32);
    GptModelOutputs target_output;
    target_output.logits            = torch::tensor({0.1f, 0.2f, 0.3f, 0.4f}, cuda_f32).reshape({1, 4});
    target_output.all_hidden_states = torch::zeros({4, 2}, cuda_f32);
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    SamplerOutput sampler_output;
    sampler_output.token_ids = torch::tensor({{0, 1, 2, 3, 2}}, cuda_i32);
    sampler_output.success   = torch::tensor({true}, cuda_bool);
    components.fake_sampler->setInputs({SamplerInputs{target_output.logits}});
    components.fake_sampler->setOutputs({sampler_output});

    GptModelOutputs draft_output;
    draft_output.logits            = torch::tensor({0.5f, 0.6f, 0.7f, 0.8f}, cuda_f32).reshape({1, 4});
    draft_output.all_hidden_states = torch::zeros({4, 2}, cuda_f32);
    components.fake_fast_topk_sampler->setInputs({draft_output.logits});
    components.fake_fast_topk_sampler->setOutputs(
        {spec::FastTopKSamplerOutput{torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}, cuda_f32).reshape({1, 4}),
                                     torch::tensor({1}, cuda_i32).reshape({1, 1})}});

    components.fake_fast_topk_sampler->setSkipInputCheck(true);
    auto* raw_fast_topk_sampler = components.fake_fast_topk_sampler.get();
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    std::shared_ptr<MtpTestCudaStreamGate> draft_gate;
    std::promise<void>                     draft_entered;
    auto                                   draft_entered_fut = draft_entered.get_future();
    components.executor->setDraftModel(
        std::make_unique<GatedPrefillDraftModel>(draft_output, &draft_gate, std::move(draft_entered)));

    const auto compute_stream = cuda_graph::graphGetStreamFromPool(false);
    ASSERT_NE(compute_stream, cuda_graph::toGraphStream(executor.collect_metrics_stream_));
    cuda_graph::graphDeviceSynchronize();

    auto process_fut = std::async(std::launch::async, [&]() {
        cuda_graph::GraphStreamGuard guard(compute_stream);
        return executor.process(ScheduleOutput{{stream}});
    });
    ASSERT_EQ(draft_entered_fut.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    ASSERT_TRUE(draft_gate != nullptr);
    ASSERT_TRUE(draft_gate->waitUntilEntered());

    // Prefill dispatch must complete using only target_sample D2H on collect_metrics_stream_
    // while draft_model_forward remains gated on compute_stream.
    ASSERT_EQ(process_fut.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_TRUE(process_fut.get().ok());

    draft_gate->release();
    compute_stream.synchronize();
    EXPECT_FALSE(draft_gate->timedOut());
    draft_gate.reset();
    checkTensorEqual(raw_fast_topk_sampler->lastLogits(), raw_fast_topk_sampler->popExpectedLogits());

    EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 2}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    auto sp_output_buffer = stream->getSPOutputBuffer();
    ASSERT_TRUE(sp_output_buffer->propose_tokens_gpu.defined());
    EXPECT_EQ((std::vector<int>{1}), toVec<int>(sp_output_buffer->propose_tokens_gpu));
    ASSERT_TRUE(sp_output_buffer->all_probs.defined());
    EXPECT_EQ((std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f}), toVec<float>(sp_output_buffer->all_probs));
}
#endif

namespace {

class CountingRealSampler final: public Sampler {
public:
    CountingRealSampler(const SamplerInitParams& params, size_t* forward_calls):
        Sampler(params), forward_calls_(forward_calls) {}

    SamplerOutput forward(const SamplerInputs& inputs) override {
        ++(*forward_calls_);
        return Sampler::forward(inputs);
    }

private:
    size_t* forward_calls_;
};

}  // namespace

TEST_F(MtpExecutorTest, testBorrowedGraphLogitsFlagsOnDraftDecodeAndTargetVerify) {
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto make_cuda_out = [&](int64_t logit_rows, int64_t vocab, int64_t hidden_rows, int64_t hidden) {
        GptModelOutputs out;
        out.logits            = torch::randn({logit_rows, vocab}, cuda_f32);
        out.all_hidden_states = torch::zeros({hidden_rows, hidden}, cuda_f32);
        return out;
    };

    for (const bool disable_borrow : {false, true}) {
        SCOPED_TRACE(disable_borrow);
        MtpExecutorTestConfig test_config;
        test_config.gen_num_per_cycle   = 4;
        test_config.vocab_size_override = 4;
        auto components                 = createMtpExecutorComponents(test_config);

        auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
        auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
        auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}}, cuda_f32);
        StreamSpecUpdateInfo spec_update_info{
            stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};
        auto stream = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
        stream->generateConfig()->do_sample     = false;
        stream->generateConfig()->return_logits = disable_borrow;

        components.fake_draft_model->setSkipInputCheck(true);
        components.fake_target_model->setSkipInputCheck(true);
        components.fake_draft_prefill_model->setSkipInputCheck(true);

        std::vector<bool> draft_decode_borrow_flags;
        std::vector<bool> target_verify_borrow_flags;
        std::vector<bool> draft_prefill_borrow_flags;
        components.fake_draft_model->forward_hook = [&](GptModelInputs& inputs) {
            draft_decode_borrow_flags.push_back(inputs.allow_borrowed_graph_logits);
        };
        components.fake_target_model->forward_hook = [&](GptModelInputs& inputs) {
            target_verify_borrow_flags.push_back(inputs.allow_borrowed_graph_logits);
        };
        components.fake_draft_prefill_model->forward_hook = [&](GptModelInputs& inputs) {
            draft_prefill_borrow_flags.push_back(inputs.allow_borrowed_graph_logits);
        };

        for (size_t i = 0; i < 3; ++i) {
            components.fake_draft_model->setOutputs({make_cuda_out(1, 4, 1, 2)});
        }
        components.fake_target_model->setOutputs({make_cuda_out(5, 4, 5, 2)});
        components.fake_draft_prefill_model->setOutputs({make_cuda_out(1, 4, 5, 2)});

        // Install CountingRealSampler (leaving real SpeculativeSampler) so borrow semantics match serving.
        size_t sampler_calls = 0;
        setupFakeModelsWithRealSamplers(components.executor.get(),
                                        std::move(components.fake_target_model),
                                        std::move(components.fake_draft_model),
                                        std::make_unique<spec::FastTopKSampler>(),
                                        std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), 4),
                                        std::make_unique<CountingRealSampler>(SamplerInitParams{16, false}, &sampler_calls),
                                        std::move(components.fake_draft_prefill_model));
        components.executor->has_custom_samplers_for_test_ = false;

        auto status = components.executor->process(ScheduleOutput{{stream}});
        ASSERT_TRUE(status.ok()) << status.ToString();
        EXPECT_EQ(draft_decode_borrow_flags, (std::vector<bool>{true, true, true}));
        EXPECT_EQ(target_verify_borrow_flags, (std::vector<bool>{!disable_borrow}));
        EXPECT_EQ(draft_prefill_borrow_flags, (std::vector<bool>{false}));
        EXPECT_EQ(sampler_calls, disable_borrow ? 1u : 0u);
    }
}

TEST_F(MtpExecutorTest, testGreedyTargetVerifyFastPathParityWithSlowPath) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    for (const auto dtype : {torch::kBFloat16, torch::kFloat32}) {
        for (const size_t batch_size : {1u, 2u, 4u}) {
            for (const size_t propose_step : {1u, 4u, 8u}) {
                SCOPED_TRACE(testing::Message()
                             << "dtype=" << dtype << " batch_size=" << batch_size << " propose_step=" << propose_step);
                constexpr size_t vocab_size = 16;

                torch::manual_seed(static_cast<uint64_t>(batch_size * 100 + propose_step));
                std::vector<GptModelOutputs> draft_outputs;
                for (size_t s = 0; s + 1 < propose_step; ++s) {
                    GptModelOutputs d_out;
                    d_out.logits            = torch::randn({(int64_t)batch_size, (int64_t)vocab_size},
                                                torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
                    d_out.all_hidden_states = torch::randn({(int64_t)batch_size, 2}, torch::kFloat32).to(torch::kCUDA);
                    draft_outputs.push_back(d_out);
                }

                GptModelOutputs target_output;
                const int64_t   total_verify_rows = static_cast<int64_t>(batch_size * (propose_step + 1));
                target_output.logits = torch::randn({total_verify_rows, (int64_t)vocab_size},
                                                    torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
                // Keep logits strictly unique on non-tie rows so BF16 random values never
                // collide between FlashInfer top_k=1 softmax and argmax.
                for (int64_t r = 2; r < total_verify_rows; ++r) {
                    const int64_t peak = (r * 5 + 3) % static_cast<int64_t>(vocab_size);
                    target_output.logits[r][peak] += 10.0f;
                }
                // Exercise smallest-index tie breaking and all -inf rows on batch item 0 (do_sample=false).
                target_output.logits[0].zero_();
                target_output.logits[0][3] = 50.0f;
                target_output.logits[0][7] = 50.0f;
                target_output.logits[1].fill_(-std::numeric_limits<float>::infinity());
                target_output.all_hidden_states =
                    torch::randn({total_verify_rows, 2}, torch::kFloat32).to(torch::kCUDA);

                GptModelOutputs next_draft_output;
                next_draft_output.logits = torch::randn({(int64_t)batch_size, (int64_t)vocab_size},
                                                        torch::TensorOptions().dtype(dtype).device(torch::kCUDA));
                next_draft_output.all_hidden_states =
                    torch::randn({total_verify_rows, 2}, torch::kFloat32).to(torch::kCUDA);

                auto run_pipeline = [&](bool use_fast_path, size_t& out_sampler_calls) {
                    MtpExecutorTestConfig test_config;
                    test_config.gen_num_per_cycle   = propose_step;
                    test_config.vocab_size_override = vocab_size;
                    auto components                 = createMtpExecutorComponents(test_config);

                    std::list<GenerateStreamPtr> streams;
                    for (size_t b = 0; b < batch_size; ++b) {
                        auto new_tok                   = torch::tensor({{(int32_t)((b + 1) % vocab_size)}}, torch::kInt32);
                        auto hid                       = torch::full({1, 2}, static_cast<float>(b + 1) * 0.1f);
                        auto probs                     = torch::zeros({1, (int64_t)vocab_size}, cuda_f32);
                        probs[0][(b + 2) % vocab_size] = 1.0f;
                        // Match row 0's argmax token (3) for batch 0 so partial/bonus accept branches execute.
                        const int32_t propose_tok =
                            (b == 0) ? 3 : static_cast<int32_t>((b + 2) % vocab_size);
                        StreamSpecUpdateInfo info{
                            new_tok, 1, torch::tensor({propose_tok}, cuda_i32.device(torch::kCPU)), hid, probs};
                        auto s = createDecodeStream(
                            components.model_config, components.runtime_config, components.resource_context, {0, 1}, info);
                        if (b % 2 == 0) {
                            s->generateConfig()->do_sample = false;
                            s->generateConfig()->top_k     = 8;
                        } else {
                            // Verify do_sample=true with top_k=1 and identity penalties takes fast path safely.
                            s->generateConfig()->do_sample          = true;
                            s->generateConfig()->top_k              = 1;
                            s->generateConfig()->temperature        = 1.0f;
                            s->generateConfig()->repetition_penalty = 1.0f;
                            s->generateConfig()->presence_penalty   = 0.0f;
                            s->generateConfig()->frequency_penalty  = 0.0f;
                        }
                        if (batch_size >= 4 && b == 3) {
                            s->generateConfig()->force_sp_accept = true;
                        }
                        streams.push_back(s);
                    }

                    components.fake_draft_model->setSkipInputCheck(true);
                    components.fake_target_model->setSkipInputCheck(true);
                    components.fake_draft_prefill_model->setSkipInputCheck(true);
                    for (const auto& d_out : draft_outputs) {
                        components.fake_draft_model->setOutputs({d_out});
                    }
                    auto run_target_output = target_output;
                    if (!use_fast_path && run_target_output.logits.scalar_type() != torch::kFloat32) {
                        // Slow-path Sampler::forward expects FP32 target logits (matching PyWrappedModel target lm_head).
                        // BF16 -> FP32 widening is lossless, so parity checks native BF16 fast-path argmax against FP32 Sampler.
                        run_target_output.logits = run_target_output.logits.to(torch::kFloat32);
                    }
                    components.fake_target_model->setOutputs({run_target_output});
                    components.fake_draft_prefill_model->setOutputs({next_draft_output});

                    out_sampler_calls = 0;
                    setupFakeModelsWithRealSamplers(
                        components.executor.get(),
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::make_unique<spec::FastTopKSampler>(),
                        std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), propose_step),
                        std::make_unique<CountingRealSampler>(
                            SamplerInitParams{(propose_step + 1) * batch_size + 4, false}, &out_sampler_calls),
                        std::move(components.fake_draft_prefill_model));
                    components.executor->has_custom_samplers_for_test_ = !use_fast_path;

                    auto status = components.executor->process(ScheduleOutput{streams});
                    EXPECT_TRUE(status.ok()) << status.ToString();
                    return streams;
                };

                size_t fast_sampler_calls = 0;
                size_t slow_sampler_calls = 0;
                auto   fast_streams       = run_pipeline(/*use_fast_path=*/true, fast_sampler_calls);
                auto   slow_streams       = run_pipeline(/*use_fast_path=*/false, slow_sampler_calls);

                EXPECT_EQ(fast_sampler_calls, 0u);
                EXPECT_EQ(slow_sampler_calls, 1u);

                auto fast_it = fast_streams.begin();
                auto slow_it = slow_streams.begin();
                for (; fast_it != fast_streams.end() && slow_it != slow_streams.end(); ++fast_it, ++slow_it) {
                    EXPECT_EQ((*fast_it)->getCompleteTokenIds()->completeTokenIdsVec(0),
                              (*slow_it)->getCompleteTokenIds()->completeTokenIdsVec(0));
                    auto fast_sp = (*fast_it)->getSPOutputBuffer();
                    auto slow_sp = (*slow_it)->getSPOutputBuffer();
                    ASSERT_TRUE(fast_sp != nullptr && slow_sp != nullptr);
                    EXPECT_TRUE(torch::equal(fast_sp->tokens.cpu(), slow_sp->tokens.cpu()));
                    EXPECT_TRUE(torch::equal(fast_sp->all_probs.cpu(), slow_sp->all_probs.cpu()));
                }
            }
        }
    }
}

TEST_F(MtpExecutorTest, testGreedyTargetVerifyFastPathFallsBackWhenStreamIneligible) {
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    struct FallbackCase {
        const char*                        name;
        std::function<void(GenerateStream*)> mutate_stream;
    };
    const std::vector<FallbackCase> cases = {
        {"stochastic_top_k_gt_1",
         [](GenerateStream* s) {
             s->generateConfig()->do_sample = true;
             s->generateConfig()->top_k     = 2;
         }},
        {"top_k_1_with_non_unit_temperature",
         [](GenerateStream* s) {
             s->generateConfig()->do_sample   = true;
             s->generateConfig()->top_k       = 1;
             s->generateConfig()->temperature = 0.8f;
         }},
        {"top_k_1_with_repetition_penalty",
         [](GenerateStream* s) {
             s->generateConfig()->do_sample          = true;
             s->generateConfig()->top_k              = 1;
             s->generateConfig()->repetition_penalty = 1.2f;
         }},
        {"return_logits", [](GenerateStream* s) { s->generateConfig()->return_logits = true; }},
        {"return_softmax_probs", [](GenerateStream* s) { s->generateConfig()->return_softmax_probs = true; }},
        {"return_cum_log_probs", [](GenerateStream* s) { s->generateConfig()->return_cum_log_probs = true; }},
        {"calculate_loss", [](GenerateStream* s) { s->generateConfig()->calculate_loss = 1; }},
        {"return_all_probs_requested",
         [](GenerateStream* s) { s->generateConfig()->return_all_probs = ReturnAllProbsMode::ORIGINAL; }},
    };

    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.name);
        MtpExecutorTestConfig test_config;
        test_config.gen_num_per_cycle   = 2;
        test_config.vocab_size_override = 4;
        auto components                 = createMtpExecutorComponents(test_config);

        auto                 stream_new_tokens        = torch::tensor({{2}}, torch::kInt32);
        auto                 stream_hidden_states     = torch::tensor({{0.03f, 0.04f}});
        auto                 stream_draft_token_probs = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}}, cuda_f32);
        StreamSpecUpdateInfo spec_update_info{
            stream_new_tokens, 1, torch::tensor({3}, torch::kInt32), stream_hidden_states, stream_draft_token_probs};
        auto stream = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
        // Start from a fast-path-eligible greedy config so each subcase isolates one fallback reason.
        stream->generateConfig()->do_sample = false;
        tc.mutate_stream(stream.get());

        components.fake_draft_model->setSkipInputCheck(true);
        components.fake_target_model->setSkipInputCheck(true);
        components.fake_draft_prefill_model->setSkipInputCheck(true);
        GptModelOutputs draft_output;
        draft_output.logits            = torch::randn({1, 4}, cuda_f32);
        draft_output.all_hidden_states = torch::zeros({1, 2}, cuda_f32);
        components.fake_draft_model->setOutputs({draft_output});

        GptModelOutputs target_output;
        target_output.logits            = torch::randn({3, 4}, cuda_f32);
        target_output.all_hidden_states = torch::zeros({3, 2}, cuda_f32);
        components.fake_target_model->setOutputs({target_output});
        GptModelOutputs next_draft_output;
        next_draft_output.logits            = torch::randn({1, 4}, cuda_f32);
        next_draft_output.all_hidden_states = torch::zeros({3, 2}, cuda_f32);
        components.fake_draft_prefill_model->setOutputs({next_draft_output});

        size_t sampler_calls = 0;
        setupFakeModelsWithRealSamplers(components.executor.get(),
                                        std::move(components.fake_target_model),
                                        std::move(components.fake_draft_model),
                                        std::make_unique<spec::FastTopKSampler>(),
                                        std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), 2),
                                        std::make_unique<CountingRealSampler>(SamplerInitParams{16, false}, &sampler_calls),
                                        std::move(components.fake_draft_prefill_model));
        components.executor->has_custom_samplers_for_test_ = false;

        auto status = components.executor->process(ScheduleOutput{{stream}});
        ASSERT_TRUE(status.ok()) << status.ToString();
        EXPECT_EQ(sampler_calls, 1u);
    }
}

TEST(SpeculativeExecutionConfigTest, DynamicKScheduleParsingAndResolution) {
    SpeculativeExecutionConfig cfg;
    cfg.gen_num_per_cycle  = 12;
    cfg.dynamic_k_schedule = "   ";
    EXPECT_TRUE(cfg.parseDynamicKSchedule().empty());
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(1), 12u);
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(64), 12u);

    cfg.dynamic_k_schedule = " 4 : 12 , 8:8, 48 : 4 ";
    const auto tiers       = cfg.parseDynamicKSchedule();
    ASSERT_EQ(tiers.size(), 3u);
    EXPECT_EQ(tiers[0].max_bs, 4u);
    EXPECT_EQ(tiers[0].k, 12u);
    EXPECT_EQ(tiers[1].max_bs, 8u);
    EXPECT_EQ(tiers[1].k, 8u);
    EXPECT_EQ(tiers[2].max_bs, 48u);
    EXPECT_EQ(tiers[2].k, 4u);

    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(1), 12u);
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(4), 12u);
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(5), 8u);
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(8), 8u);
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(9), 4u);
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(48), 4u);
    EXPECT_EQ(cfg.resolveProposeStepForBatchSize(96), 4u);

    // Single-step speculative decode allows k=1.
    SpeculativeExecutionConfig single_cfg;
    single_cfg.gen_num_per_cycle  = 1;
    single_cfg.dynamic_k_schedule = "4:1";
    EXPECT_EQ(single_cfg.resolveProposeStepForBatchSize(2), 1u);

    // Invalid schedules fail fast.
    for (const std::string& invalid : {std::string("4:12,4:8"),
                                       std::string("8:8,4:12"),
                                       std::string("4:14"),
                                       std::string("4:1"),
                                       std::string("0:4"),
                                       std::string("4:0"),
                                       std::string("4"),
                                       std::string("4:8:2"),
                                       std::string(",4:8"),
                                       std::string("abc:4")}) {
        SCOPED_TRACE(invalid);
        SpeculativeExecutionConfig bad = cfg;
        bad.dynamic_k_schedule         = invalid;
        EXPECT_THROW(bad.parseDynamicKSchedule(), std::exception);
    }
}

TEST_F(MtpExecutorTest, DynamicKScheduleAdaptsProposeStepAcrossBatchSizesAndSamplingModes) {
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    // Invalid schedule must fail fast during MtpExecutor construction.
    {
        MtpExecutorTestConfig bad_cfg;
        bad_cfg.gen_num_per_cycle  = 4;
        bad_cfg.dynamic_k_schedule = "2:8";
        EXPECT_THROW(createMtpExecutorComponents(bad_cfg), std::exception);
    }

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = 4;
    test_config.vocab_size_override = 4;
    test_config.dynamic_k_schedule  = "1:4,4:2";
    auto components                 = createMtpExecutorComponents(test_config);
    components.model_config.special_tokens.eos_token_id = -1;

    std::vector<int32_t> target_input_lengths;
    components.fake_target_model->forward_hook = [&](GptModelInputs& inputs) {
        auto host_lens = inputs.input_lengths.cpu().contiguous();
        const auto* p  = host_lens.data_ptr<int32_t>();
        target_input_lengths.assign(p, p + host_lens.numel());
    };
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_target_model->setSkipInputCheck(true);
    components.fake_draft_prefill_model->setSkipInputCheck(true);

    // Step 1 (batch_size=1, greedy): resolves K=4 -> 3 draft decode calls, target verify width 5.
    auto make_stream = [&](bool stochastic) {
        auto                 new_tok = torch::tensor({{2}}, torch::kInt32);
        auto                 hid     = torch::tensor({{0.03f, 0.04f}});
        auto                 probs   = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}}, cuda_f32);
        StreamSpecUpdateInfo info{new_tok, 1, torch::tensor({3}, torch::kInt32), hid, probs};
        auto                 s = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, info);
        s->generateConfig()->max_new_tokens = 32;
        s->generateConfig()->do_sample      = stochastic;
        s->generateConfig()->top_k          = stochastic ? 2 : 1;
        return s;
    };

    auto s1 = make_stream(/*stochastic=*/false);

    auto enqueue_step_outputs = [&](size_t bs, size_t k) {
        for (size_t step = 0; step + 1 < k; ++step) {
            GptModelOutputs d_out;
            d_out.logits            = torch::randn({static_cast<int64_t>(bs), 4}, cuda_f32);
            d_out.all_hidden_states = torch::zeros({static_cast<int64_t>(bs), 2}, cuda_f32);
            components.fake_draft_model->setOutputs({d_out});
        }
        GptModelOutputs t_out;
        t_out.logits            = torch::randn({static_cast<int64_t>(bs * (k + 1)), 4}, cuda_f32);
        t_out.all_hidden_states = torch::zeros({static_cast<int64_t>(bs * (k + 1)), 2}, cuda_f32);
        components.fake_target_model->setOutputs({t_out});

        GptModelOutputs p_out;
        p_out.logits            = torch::randn({static_cast<int64_t>(bs), 4}, cuda_f32);
        p_out.all_hidden_states = torch::zeros({static_cast<int64_t>(bs * (k + 1)), 2}, cuda_f32);
        components.fake_draft_prefill_model->setOutputs({p_out});
    };

    enqueue_step_outputs(/*bs=*/1, /*k=*/4);
    enqueue_step_outputs(/*bs=*/2, /*k=*/2);

    size_t sampler_calls = 0;
    auto*  draft_ptr     = components.fake_draft_model.get();
    setupFakeModelsWithRealSamplers(components.executor.get(),
                                    std::move(components.fake_target_model),
                                    std::move(components.fake_draft_model),
                                    std::make_unique<spec::FastTopKSampler>(),
                                    std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), 4),
                                    std::make_unique<CountingRealSampler>(SamplerInitParams{16, false}, &sampler_calls),
                                    std::move(components.fake_draft_prefill_model));
    components.executor->has_custom_samplers_for_test_ = false;

    ASSERT_TRUE(components.executor->process(ScheduleOutput{{s1}}).ok());
    EXPECT_EQ(draft_ptr->forwardCount(), 3u);
    EXPECT_EQ(target_input_lengths, (std::vector<int32_t>{5}));
    EXPECT_EQ(sampler_calls, 0u);
    EXPECT_EQ(s1->speculativeAcceptedTokensPerPos().size(), 4u);

    // Step 2 (batch_size=2, stochastic): resolves K=2 -> +1 draft decode call (total 4), target verify width 3.
    auto s2 = make_stream(/*stochastic=*/true);
    s1->generateConfig()->do_sample = true;
    s1->generateConfig()->top_k     = 2;
    auto status                     = components.executor->process(ScheduleOutput{{s1, s2}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(draft_ptr->forwardCount(), 4u);
    EXPECT_EQ(target_input_lengths, (std::vector<int32_t>{3, 3}));
    EXPECT_EQ(sampler_calls, 1u);
    EXPECT_EQ(s1->speculativeAcceptedTokensPerPos().size(), 4u);
    EXPECT_EQ(s2->speculativeAcceptedTokensPerPos().size(), 2u);
}

TEST_F(MtpExecutorTest, testEnsureModelInputsOnCudaStagesComboPositionIds) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle      = 4;
    test_config.position_id_len_factor = 3;
    auto components                    = createMtpExecutorComponents(test_config);
    auto* executor                     = components.executor.get();

    // 1. Disabled device-input mode leaves CPU combo_position_ids untouched.
    executor->force_device_input_for_test_ = false;
    GptModelInputs disabled_input;
    disabled_input.combo_position_ids = torch::tensor({1, 2, 3}, torch::kInt32);
    executor->ensureModelInputsOnCuda(disabled_input, "test.disabled");
    EXPECT_FALSE(disabled_input.combo_position_ids.is_cuda());

    // 2. Enabled device-input mode stages pinned CPU, unpinned CPU, empty CPU, and keeps CUDA/undefined intact.
    executor->force_device_input_for_test_ = true;
    const auto pinned_i32                  = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    auto       pinned_pos                  = torch::tensor({10, 20, 30}, pinned_i32);
    auto       unpinned_pos                = torch::tensor({40, 50, 60}, torch::kInt32);
    auto       cuda_pos                    = torch::tensor({70, 80, 90}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    void*      cuda_pos_ptr                = cuda_pos.data_ptr();

    executor->buffer_holder_.tensors.clear();
    GptModelInputs pinned_input;
    pinned_input.combo_position_ids = pinned_pos;
    executor->ensureModelInputsOnCuda(pinned_input, "test.pinned");
    EXPECT_TRUE(pinned_input.combo_position_ids.is_cuda());
    EXPECT_EQ((std::vector<int32_t>{10, 20, 30}), toVec<int32_t>(pinned_input.combo_position_ids));
    ASSERT_EQ(executor->buffer_holder_.tensors.size(), 1u);
    EXPECT_EQ(executor->buffer_holder_.tensors.front().data_ptr(), pinned_pos.data_ptr());

    GptModelInputs unpinned_input;
    unpinned_input.combo_position_ids = unpinned_pos;
    executor->ensureModelInputsOnCuda(unpinned_input, "test.unpinned");
    EXPECT_TRUE(unpinned_input.combo_position_ids.is_cuda());
    EXPECT_EQ((std::vector<int32_t>{40, 50, 60}), toVec<int32_t>(unpinned_input.combo_position_ids));

    GptModelInputs already_cuda_input;
    already_cuda_input.combo_position_ids = cuda_pos;
    executor->ensureModelInputsOnCuda(already_cuda_input, "test.cuda");
    EXPECT_TRUE(already_cuda_input.combo_position_ids.is_cuda());
    EXPECT_EQ(already_cuda_input.combo_position_ids.data_ptr(), cuda_pos_ptr);

    GptModelInputs empty_input;
    empty_input.combo_position_ids = torch::empty({0}, torch::kInt32);
    executor->ensureModelInputsOnCuda(empty_input, "test.empty");
    EXPECT_TRUE(empty_input.combo_position_ids.defined());
    EXPECT_TRUE(empty_input.combo_position_ids.is_cuda());
    EXPECT_EQ(empty_input.combo_position_ids.numel(), 0);
    EXPECT_EQ(empty_input.combo_position_ids.scalar_type(), torch::kInt32);

    GptModelInputs undef_input;
    executor->ensureModelInputsOnCuda(undef_input, "test.undef");
    EXPECT_FALSE(undef_input.combo_position_ids.defined());
}

TEST_F(MtpExecutorTest, testDraftModelDecodeStagesCpuComboPositionIdsForContinuation) {
    constexpr size_t batch_size   = 2;
    constexpr size_t vocab_size   = 4;
    constexpr size_t propose_step = 4;

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle      = propose_step;
    test_config.vocab_size_override    = vocab_size;
    test_config.position_id_len_factor = 3;
    auto components                    = createMtpExecutorComponents(test_config);
    components.executor->force_device_input_for_test_ = true;

    auto stream1 = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto stream2 = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {1, 2});
    auto sp1    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp1->tokens = torch::tensor({10, 11}, torch::kInt32).reshape({1, 2});
    stream1->setSPOutputBuffer(sp1);
    auto sp2    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp2->tokens = torch::tensor({20, 21}, torch::kInt32).reshape({1, 2});
    stream2->setSPOutputBuffer(sp2);
    StreamGroups stream_groups({stream1, stream2});

    // Simulate post-idle / post-prefill transition where device_positions==false leaves combo_position_ids pinned CPU.
    const auto     pinned_i32 = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    const auto     cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GptModelInputs model_input;
    model_input.combo_tokens       = torch::tensor({11, 21}, cuda_i32);
    model_input.input_lengths      = torch::tensor({1, 1}, cuda_i32);
    model_input.sequence_lengths   = torch::tensor({5, 7}, cuda_i32);
    model_input.lm_output_indexes  = torch::tensor({0, 1}, cuda_i32);
    model_input.last_hidden_states = torch::zeros({static_cast<int64_t>(batch_size), 2}, torch::kFloat32).cuda();
    model_input.combo_position_ids = torch::tensor({5, 5, 5, 7, 7, 7}, pinned_i32);
    ASSERT_FALSE(model_input.combo_position_ids.is_cuda());

    auto* draft_model = components.fake_draft_model.get();
    draft_model->setSkipInputCheck(true);
    components.fake_fast_topk_sampler->setSkipInputCheck(true);

    std::vector<bool>                 observed_pos_is_cuda;
    std::vector<std::vector<int32_t>> observed_positions;
    draft_model->forward_hook = [&](GptModelInputs& inputs) {
        observed_pos_is_cuda.push_back(inputs.combo_position_ids.is_cuda());
        observed_positions.push_back(toVec<int32_t>(inputs.combo_position_ids));
    };

    std::vector<GptModelOutputs>             draft_outputs;
    std::vector<spec::FastTopKSamplerOutput> sampler_outputs;
    for (size_t step = 0; step < propose_step - 1; ++step) {
        draft_outputs.push_back(createRandomGptModelOutputs(batch_size, vocab_size, 2));
        spec::FastTopKSamplerOutput sout;
        sout.token_ids = torch::tensor({12 + static_cast<int32_t>(step), 22 + static_cast<int32_t>(step)}, cuda_i32)
                             .reshape({static_cast<int64_t>(batch_size), 1});
        sout.all_probs = torch::zeros({static_cast<int64_t>(batch_size), static_cast<int64_t>(vocab_size)},
                                      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        sampler_outputs.push_back(std::move(sout));
    }
    draft_model->setOutputs(draft_outputs);
    components.fake_fast_topk_sampler->setOutputs(sampler_outputs);
    components.executor->setDraftModel(std::move(components.fake_draft_model));
    components.executor->setFastTopKSampler(std::move(components.fake_fast_topk_sampler));

    std::vector<torch::Tensor> draft_probs_list;
    torch::Tensor              draft_token_ids_t;
    int64_t                    model_forward_us = 0;
    components.executor->draftModelDecode(
        model_input, stream_groups, draft_probs_list, draft_token_ids_t, model_forward_us);

    EXPECT_EQ(draft_model->callMethods(),
              (std::vector<std::string>{"forward", "forwardDecodeContinuation", "forwardDecodeContinuation"}));
    EXPECT_EQ(observed_pos_is_cuda, (std::vector<bool>{true, true, true}));
    EXPECT_EQ(observed_positions[0], (std::vector<int32_t>{5, 5, 5, 7, 7, 7}));
    EXPECT_EQ(observed_positions[1], (std::vector<int32_t>{6, 6, 6, 8, 8, 8}));
    EXPECT_EQ(observed_positions[2], (std::vector<int32_t>{7, 7, 7, 9, 9, 9}));
    EXPECT_TRUE(model_input.combo_position_ids.is_cuda());
}

TEST_F(MtpExecutorTest, DirectZeroGilMultiTokenSkipsPrepareRunnersAndPreservesFallbacks) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "1");
    autil::EnvGuard device_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1");

    auto  components                        = createMtpExecutorComponents(MtpExecutorTestConfig{});
    auto* executor                          = components.executor.get();
    executor->force_async_prepare_for_test_ = true;
    ASSERT_TRUE(executor->useAsyncPrepare());
    ASSERT_EQ(executor->batch_stream_processor_->draftInputLayout(), mtp::DraftInputLayout::FIXED_WIDTH);

    auto* target_ptr        = components.fake_target_model.get();
    auto* draft_prefill_ptr = components.fake_draft_prefill_model.get();
    target_ptr->setSkipInputCheck(true);
    draft_prefill_ptr->setSkipInputCheck(true);
    target_ptr->setSupportsDirectTargetVerifyReplay(true);
    draft_prefill_ptr->setSupportsDirectDraftPrefillReplay(true);

    executor->setTargetModel(std::move(components.fake_target_model));
    executor->setDraftPrefillModel(std::move(components.fake_draft_prefill_model));

    const auto     cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GptModelInputs input;
    input.combo_tokens             = torch::zeros({2}, cuda_i32);
    input.input_lengths            = torch::ones({1}, cuda_i32);
    input.prefix_lengths           = torch::ones({1}, cuda_i32);
    input.sequence_lengths         = torch::full({1}, 2, cuda_i32);
    input.kv_cache_kernel_block_id = torch::tensor({{1, 2}}, cuda_i32);

    // 1) Eligible CUDA inputs + direct replay support skips both async prepare runners.
    executor->launchTargetVerifyPrepareAsync(input, 1);
    executor->launchDraftPrefillPrepareAsync(input, /*post_rejection=*/false);
    executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    executor->draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(target_ptr->prepareAttentionCount(), 0u);
    EXPECT_EQ(draft_prefill_ptr->prepareAttentionCount(), 0u);

    // 2) Fallbacks restore target_verify_prepare_runner_.
    auto warmup_in   = input;
    warmup_in.warmup = true;
    executor->launchTargetVerifyPrepareAsync(warmup_in, 1);
    executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(target_ptr->prepareAttentionCount(), 1u);

    auto pd_in          = input;
    pd_in.pd_separation = true;
    executor->launchTargetVerifyPrepareAsync(pd_in, 1);
    executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(target_ptr->prepareAttentionCount(), 2u);

    auto cpu_pfx_in             = input;
    cpu_pfx_in.prefix_lengths   = torch::ones({1}, torch::kInt32);
    cpu_pfx_in.sequence_lengths = torch::full({1}, 2, torch::kInt32);
    executor->launchTargetVerifyPrepareAsync(cpu_pfx_in, 1);
    executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(target_ptr->prepareAttentionCount(), 3u);

    target_ptr->setSupportsDirectTargetVerifyReplay(false);
    executor->launchTargetVerifyPrepareAsync(input, 1);
    executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(target_ptr->prepareAttentionCount(), 4u);
    target_ptr->setSupportsDirectTargetVerifyReplay(true);

    executor->warm_up_ = true;
    executor->launchTargetVerifyPrepareAsync(input, 1);
    executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(target_ptr->prepareAttentionCount(), 5u);
    executor->warm_up_ = false;

    // 3) Fallbacks restore draft_prefill_prepare_runner_, while COMPACT skips async draft prefill.
    executor->launchDraftPrefillPrepareAsync(warmup_in, /*post_rejection=*/false);
    executor->draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(draft_prefill_ptr->prepareAttentionCount(), 1u);

    draft_prefill_ptr->setSupportsDirectDraftPrefillReplay(false);
    executor->launchDraftPrefillPrepareAsync(input, /*post_rejection=*/false);
    executor->draft_prefill_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(draft_prefill_ptr->prepareAttentionCount(), 2u);
    draft_prefill_ptr->setSupportsDirectDraftPrefillReplay(true);

    {
        autil::EnvGuard compact_stream("RTP_LLM_STREAM_ASYNC", "0");
        autil::EnvGuard compact_device("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "0");
        ASSERT_EQ(executor->batch_stream_processor_->draftInputLayout(), mtp::DraftInputLayout::COMPACT);
        EXPECT_FALSE(executor->stageDraftPrefillPrepareAsync(input, /*post_rejection=*/false).valid);
    }

    // 4) Transactional target commit hooks disable async prepare altogether.
    target_ptr->enableSpeculativeTargetCommit();
    ASSERT_TRUE(executor->speculativeTargetTransactionsEnabled());
    EXPECT_FALSE(executor->useAsyncPrepare());
    executor->launchTargetVerifyPrepareAsync(input, 1);
    executor->target_verify_prepare_runner_.sync(cuda_graph::graphGetCurrentStream());
    EXPECT_EQ(target_ptr->prepareAttentionCount(), 5u);
}

TEST_F(MtpExecutorTest, CommitDeferredGdnStateInvokesHookAndControlsSpecSlot) {
    auto cache_config = test::makeSimpleHybridMhaCacheConfig(4, 64, /*tokens_per_block=*/64, DataType::TYPE_FP16, 2);
    auto draft_full   = test::makeMhaSpec("full1", 64, DataType::TYPE_FP16, 1, 1);
    auto draft_config = test::makeSingleLayerCacheConfig(draft_full, CacheGroupType::FULL, 64);
    cache_config.mtp_sub_configs.push_back(cache_config.mergeMTPModule(draft_config, 0, cache_config.layer_num));
    cache_config.finalizeBlockNums(64, RuntimeConfig{});

    MtpExecutorTestConfig test_config;
    test_config.sp_type           = SP_TYPE_MTP;
    test_config.gen_num_per_cycle = 4;
    auto components               = createMtpExecutorComponents(test_config, &cache_config);
    auto& executor                = *components.executor;
    executor.is_linear_attention_model_ = true;

    struct CapturedCall {
        std::vector<int32_t> accept_len;
        std::vector<int32_t> seq_len_plus_1;
        std::vector<int32_t> linear_block_map;
        int64_t              sbp                = 0;
        bool                 write_to_spec_slot = false;
    };
    std::vector<CapturedCall> calls;
    executor.setDeferredGdnCommitHookForTest([&](const torch::Tensor& accept_len,
                                                 const torch::Tensor& seq_len_plus_1,
                                                 const torch::Tensor& block_map,
                                                 int64_t              sbp,
                                                 bool                 write_to_spec_slot) {
        CapturedCall c;
        c.accept_len         = toVec<int32_t>(accept_len);
        c.seq_len_plus_1     = toVec<int32_t>(seq_len_plus_1);
        c.linear_block_map   = toVec<int32_t>(block_map);
        c.sbp                = sbp;
        c.write_to_spec_slot = write_to_spec_slot;
        calls.push_back(std::move(c));
    });

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    // 1) Hybrid 3D block table extracts LINEAR group row (group 0) and defaults write_to_spec_slot=true.
    GptModelInputs inputs_3d;
    inputs_3d.prefix_lengths          = torch::tensor({61, 127}, torch::kInt32);
    inputs_3d.sequence_lengths_plus_1 = torch::tensor({62, 128}, cuda_i32);
    inputs_3d.kv_cache_kernel_block_id =
        torch::tensor({{{11, 12, 13}, {21, 22, 23}}, {{91, 92, 93}, {94, 95, 96}}}, cuda_i32);
    inputs_3d.kv_cache_group_tags = {"linear", "full1"};
    auto accept_len               = torch::tensor({1, 5}, cuda_i32);
    ASSERT_TRUE(executor.commitDeferredGdnState(accept_len, inputs_3d, /*batch_size=*/2).ok());
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].accept_len, (std::vector<int32_t>{1, 5}));
    EXPECT_EQ(calls[0].seq_len_plus_1, (std::vector<int32_t>{62, 128}));
    EXPECT_EQ(calls[0].linear_block_map, (std::vector<int32_t>{11, 12, 13, 21, 22, 23}));
    EXPECT_EQ(calls[0].sbp, 64);
    EXPECT_TRUE(calls[0].write_to_spec_slot);

    // 2) Enabling deferred linear scratch flips write_to_spec_slot=false and derives seq_len_plus_1 from prefix_lengths.
    executor.setDeferredLinearScratchEnabledForTest(true);
    GptModelInputs inputs_pfx_only;
    inputs_pfx_only.prefix_lengths           = torch::tensor({64, 190}, cuda_i32);
    inputs_pfx_only.kv_cache_kernel_block_id = torch::tensor({{31, 32}, {41, 42}}, cuda_i32);
    auto accept_2d                           = torch::tensor({3, 2}, cuda_i32);
    ASSERT_TRUE(executor.commitDeferredGdnState(accept_2d, inputs_pfx_only, /*batch_size=*/2).ok());
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[1].accept_len, (std::vector<int32_t>{3, 2}));
    EXPECT_EQ(calls[1].seq_len_plus_1, (std::vector<int32_t>{65, 191}));
    EXPECT_EQ(calls[1].linear_block_map, (std::vector<int32_t>{31, 32, 41, 42}));
    EXPECT_FALSE(calls[1].write_to_spec_slot);

    // 3) Fake streams, empty batches, and linear-replay rounds safely no-op without invoking commit.
    GptModelInputs fake_inputs = inputs_3d;
    fake_inputs.is_fake_stream = true;
    ASSERT_TRUE(executor.commitDeferredGdnState(accept_len, fake_inputs, /*batch_size=*/2).ok());
    ASSERT_TRUE(executor.commitDeferredGdnState(accept_len, inputs_3d, /*batch_size=*/0).ok());
    GptModelInputs replay_inputs = inputs_pfx_only;
    replay_inputs.linear_replay.emplace();
    ASSERT_TRUE(executor.commitDeferredGdnState(accept_2d, replay_inputs, /*batch_size=*/2).ok());
    EXPECT_EQ(calls.size(), 2u);

    // 4) Missing block table on active linear decode returns InvalidArgumentError.
    GptModelInputs bad_inputs = inputs_3d;
    bad_inputs.kv_cache_kernel_block_id = torch::Tensor();
    EXPECT_FALSE(executor.commitDeferredGdnState(accept_len, bad_inputs, /*batch_size=*/2).ok());
}

TEST_F(MtpExecutorTest, PrefillStepPropagatesHostPrefixLengthsShadowToDraftModel) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = 2;
    test_config.vocab_size_override = 16;
    auto components                 = createMtpExecutorComponents(test_config);
    components.executor->force_device_input_for_test_ = true;

    std::vector<int> prompt_tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto stream = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, prompt_tokens);
    stream->setReuseLength(4);
    stream->generateConfig()->do_sample      = false;
    stream->generateConfig()->max_new_tokens = 8;

    // 1) Directly verify populatePrefillPrefixLengthsHost builds CPU shadow when prefix_lengths is on CUDA.
    {
        GptModelInputs cuda_pfx_inputs;
        cuda_pfx_inputs.prefix_lengths = torch::tensor({4}, cuda_i32);
        components.executor->populatePrefillPrefixLengthsHost(StreamGroups({stream}), cuda_pfx_inputs);
        ASSERT_TRUE(cuda_pfx_inputs.prefix_lengths_host.defined());
        EXPECT_TRUE(cuda_pfx_inputs.prefix_lengths_host.is_cpu());
        EXPECT_EQ(toVec<int32_t>(cuda_pfx_inputs.prefix_lengths_host), (std::vector<int32_t>{4}));
    }

    // 2) End-to-end prefillStep propagates host prefix_lengths_host into draft_model_->forward.
    torch::Tensor captured_draft_prefix;
    torch::Tensor captured_draft_prefix_host;
    components.fake_target_model->setSkipInputCheck(true);
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->forward_hook = [&](GptModelInputs& inputs) {
        captured_draft_prefix      = inputs.prefix_lengths;
        captured_draft_prefix_host = inputs.prefix_lengths_host;
    };

    GptModelOutputs target_output;
    auto            target_logits = torch::zeros({1, 16}, cuda_f32);
    target_logits[0][11]          = 10.0f;
    target_output.logits          = target_logits;
    target_output.all_hidden_states = torch::zeros({6, 2}, cuda_f32);
    components.fake_target_model->setOutputs({target_output});

    GptModelOutputs draft_output;
    auto            draft_logits = torch::zeros({1, 16}, cuda_f32);
    draft_logits[0][12]          = 10.0f;
    draft_output.logits          = draft_logits;
    draft_output.all_hidden_states = torch::zeros({6, 2}, cuda_f32);
    components.fake_draft_model->setOutputs({draft_output});

    setupFakeModelsWithRealSamplers(components.executor.get(),
                                    std::move(components.fake_target_model),
                                    std::move(components.fake_draft_model),
                                    std::make_unique<spec::FastTopKSampler>(),
                                    std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), 2),
                                    std::make_unique<Sampler>(SamplerInitParams{16, false}));

    auto status = components.executor->process(ScheduleOutput{{stream}});
    ASSERT_TRUE(status.ok()) << status.ToString();
    ASSERT_TRUE(captured_draft_prefix.defined());
    EXPECT_EQ(toVec<int32_t>(captured_draft_prefix.cpu()), (std::vector<int32_t>{4}));
    ASSERT_TRUE(captured_draft_prefix_host.defined());
    EXPECT_TRUE(captured_draft_prefix_host.is_cpu());
    EXPECT_EQ(toVec<int32_t>(captured_draft_prefix_host), (std::vector<int32_t>{4}));
}

TEST_F(MtpExecutorTest, GreedyFastPathSkipsBookkeepingSyncUnderDropBroadSync) {
    autil::EnvGuard stream_async_env("RTP_LLM_STREAM_ASYNC", "1");
    autil::EnvGuard async_dev_env("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1");
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle   = 2;
    test_config.vocab_size_override = 16;
    auto components                 = createMtpExecutorComponents(test_config);
    auto& executor                  = *components.executor;
    executor.force_stream_async_for_test_       = true;
    executor.force_async_device_state_for_test_ = true;
    executor.force_drop_broad_sync_for_test_    = true;

    components.model_config.max_seq_len = 128;
    components.model_config.vocab_size  = 16;

    StreamSpecUpdateInfo init_update{
        torch::tensor({{2}}, torch::kInt32),
        1,
        torch::tensor({3}, torch::kInt32),
        torch::tensor({{0.03f, 0.04f}}),
        torch::zeros({1, 16}, cuda_f32),
    };
    auto stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, init_update);
    stream->generateConfig()->do_sample      = false;
    stream->generateConfig()->max_new_tokens = 16;

    // Publish device state mirroring an active async bookkeeping worker in flight.
    GenerateStream::MtpAsyncDeviceState dev_state;
    dev_state.accept_len_gpu             = torch::tensor({1}, cuda_i32);
    dev_state.accept_tokens_gpu          = torch::tensor({{2, 0, 0}}, cuda_i32);
    dev_state.propose_tokens_gpu         = torch::tensor({{3, 0}}, cuda_i32);
    dev_state.next_seq_len_gpu           = torch::tensor({3}, cuda_i32);
    dev_state.last_hidden_states_gpu     = torch::zeros({1, 2}, cuda_f32);
    dev_state.draft_all_probs_gpu        = torch::zeros({1, 16}, cuda_f32);
    dev_state.next_seq_len_upper_bound   = 3;
    stream->setMtpAsyncDeviceState(std::move(dev_state));
    stream->incPendingAsyncBookkeeping();

    // Hold spec_bookkeeping_runner_ busy across process(); greedy fast path must not join it.
    std::promise<void>        worker_entered;
    std::promise<void>        release_worker;
    std::shared_future<void>  release_future = release_worker.get_future().share();
    executor.spec_bookkeeping_runner_.launch([&worker_entered, release_future]() {
        worker_entered.set_value();
        release_future.wait();
    });
    worker_entered.get_future().wait();

    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_target_model->setSkipInputCheck(true);
    components.fake_draft_prefill_model->setSkipInputCheck(true);

    bool released_in_draft_prefill = false;
    components.fake_draft_prefill_model->forward_hook = [&](GptModelInputs&) {
        // Reaching draft prefill forward proves target verify + greedy verify fast path
        // both ran WITHOUT joining the blocked spec_bookkeeping_runner_!
        EXPECT_EQ(executor.greedyFastPathBookkeepingSkipCountForTest(), 1u);
        if (!released_in_draft_prefill) {
            released_in_draft_prefill = true;
            release_worker.set_value();
        }
    };

    GptModelOutputs draft_step0;
    auto            d_logits = torch::zeros({1, 16}, cuda_f32);
    d_logits[0][4]           = 10.0f;
    draft_step0.logits       = d_logits;
    draft_step0.all_hidden_states = torch::zeros({1, 2}, cuda_f32);
    components.fake_draft_model->setOutputs({draft_step0});

    // Align greedy fast-path logits on [t_anchor=2, d0=3, d1=4] -> accept [3, 4, 5].
    GptModelOutputs target_verify_out;
    auto            t_logits = torch::zeros({3, 16}, cuda_f32);
    t_logits[0][3]           = 10.0f;
    t_logits[1][4]           = 10.0f;
    t_logits[2][5]           = 10.0f;
    target_verify_out.logits            = t_logits;
    target_verify_out.all_hidden_states = torch::zeros({3, 2}, cuda_f32);
    components.fake_target_model->setOutputs({target_verify_out});

    GptModelOutputs draft_prefill_out;
    auto            dp_logits = torch::zeros({1, 16}, cuda_f32);
    dp_logits[0][7]           = 10.0f;
    draft_prefill_out.logits            = dp_logits;
    draft_prefill_out.all_hidden_states = torch::zeros({3, 2}, cuda_f32);
    components.fake_draft_prefill_model->setOutputs({draft_prefill_out});

    setupFakeModelsWithRealSamplers(&executor,
                                    std::move(components.fake_target_model),
                                    std::move(components.fake_draft_model),
                                    std::make_unique<spec::FastTopKSampler>(),
                                    std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), 2),
                                    std::make_unique<Sampler>(SamplerInitParams{16, false}),
                                    std::move(components.fake_draft_prefill_model));
    executor.has_custom_samplers_for_test_ = false;

    const auto status = executor.process(ScheduleOutput{{stream}});
    if (!released_in_draft_prefill) {
        released_in_draft_prefill = true;
        release_worker.set_value();
    }
    stream->decPendingAsyncBookkeepingAndMaybeRelease();
    executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());

    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_TRUE(released_in_draft_prefill);
    EXPECT_EQ(executor.greedyFastPathBookkeepingSkipCountForTest(), 1u);
}

TEST_F(MtpExecutorTest, DispatchDecodeAsyncFusedPrepareMatchesReferenceAcrossHybridDtypes) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    for (const auto hidden_dtype : {torch::kBFloat16, torch::kHalf}) {
        for (const auto accept_dtype : {torch::kInt32, torch::kInt64}) {
            SCOPED_TRACE(hidden_dtype == torch::kBFloat16 ? "bf16" : "fp16");
            auto cache_config =
                test::makeSimpleHybridMhaCacheConfig(/*layer_num=*/4, /*block_num=*/64, /*tokens_per_block=*/4,
                                                     DataType::TYPE_FP16, /*linear_stride=*/2);
            auto draft_full   = test::makeMhaSpec("full1", 4, DataType::TYPE_FP16, 1, 1);
            auto draft_config = test::makeSingleLayerCacheConfig(draft_full, CacheGroupType::FULL, 64);
            cache_config.mtp_sub_configs.push_back(
                cache_config.mergeMTPModule(draft_config, 0, cache_config.layer_num));
            cache_config.finalizeBlockNums(64, RuntimeConfig{});

            MtpExecutorTestConfig test_config;
            test_config.sp_type           = SP_TYPE_MTP;
            test_config.gen_num_per_cycle = 4;
            test_config.vocab_size        = 32;
            auto components               = createMtpExecutorComponents(test_config, &cache_config);
            auto& executor                = *components.executor;
            components.resource_context.cache_manager = executor.cache_manager_;
            executor.is_linear_attention_model_  = true;
            executor.force_device_input_for_test_ = true;

            constexpr int64_t                    kBatch      = 3;
            constexpr int64_t                    kPropose    = 4;
            constexpr int64_t                    kStride     = kPropose + 1;
            constexpr int64_t                    kHiddenSize = 16;
            const std::vector<int32_t>           init_lens{4, 5, 7};
            const std::vector<int32_t>           accept_vals{1, 3, 2};
            std::vector<GenerateStreamPtr>       streams;
            std::vector<int32_t>                 prev_seqs;

            for (int64_t b = 0; b < kBatch; ++b) {
                std::vector<int> prompt(static_cast<size_t>(init_lens[b]), 1);
                auto s = createContextStream(
                    components.model_config, components.runtime_config, components.resource_context, prompt);
                s->generateConfig()->max_new_tokens = 64;
                s->setReserveStep(5);
                auto sp_buf    = std::make_shared<SpeculativeExecutorStreamOutput>();
                sp_buf->tokens = torch::zeros({1, kStride}, torch::kInt32);
                s->setSPOutputBuffer(sp_buf);
                ASSERT_TRUE(s->initKVBlock().ok());
                s->reportEvent(StreamEvents::CanRun);
                ASSERT_EQ(s->moveToNext(), StreamState::RUNNING);
                s->setIsContextStream(false);
                if (b == 1) {
                    // Mix one row using device-resident next_seq_len_gpu vs host prev seq fallback.
                    GenerateStream::MtpAsyncDeviceState st;
                    st.next_seq_len_gpu         = torch::tensor({init_lens[b]}, cuda_i32);
                    st.next_seq_len_upper_bound = init_lens[b];
                    s->setMtpAsyncDeviceState(std::move(st));
                }
                prev_seqs.push_back(init_lens[b]);
                streams.push_back(s);
            }

            const auto&   groups = cache_config.topology().groups();
            const int64_t num_g  = static_cast<int64_t>(groups.size());
            int64_t       max_pw = 0;
            int64_t       max_kw = 0;
            for (int64_t b = 0; b < kBatch; ++b) {
                for (const auto& g : groups) {
                    max_pw = std::max<int64_t>(max_pw, streams[b]->kvCache().blocks(0, g.tag).size());
                    max_kw = std::max<int64_t>(max_kw, streams[b]->kvCache().kernelBlocks(0, g.tag).size());
                }
            }
            auto phys_cpu = torch::zeros({num_g, kBatch, max_pw}, torch::kInt32);
            auto kern_cpu = torch::zeros({num_g, kBatch, max_kw}, torch::kInt32);
            for (int64_t g = 0; g < num_g; ++g) {
                for (int64_t b = 0; b < kBatch; ++b) {
                    const auto& pb = streams[b]->kvCache().blocks(0, groups[g].tag);
                    const auto& kb = streams[b]->kvCache().kernelBlocks(0, groups[g].tag);
                    for (size_t c = 0; c < pb.size(); ++c) {
                        phys_cpu[g][b][static_cast<int64_t>(c)] = pb[c];
                    }
                    for (size_t c = 0; c < kb.size(); ++c) {
                        kern_cpu[g][b][static_cast<int64_t>(c)] = kb[c];
                    }
                }
            }
            auto phys_gpu = phys_cpu.to(cuda_i32);
            auto kern_gpu = kern_cpu.to(cuda_i32);

            auto accept_len_cpu = torch::tensor(accept_vals, torch::TensorOptions().dtype(torch::kInt32));
            auto accept_len_gpu = accept_len_cpu.to(accept_dtype == torch::kInt64 ? cuda_i64 : cuda_i32);
            auto hidden_cpu     = torch::arange(kBatch * kStride * kHiddenSize, torch::kFloat32)
                                  .reshape({kBatch * kStride, kHiddenSize})
                                  .to(hidden_dtype);

            spec::SpeculativeSamplerOutput spec_decode_output;
            spec_decode_output.accept_len        = accept_len_gpu;
            spec_decode_output.accept_tokens     = torch::ones({kBatch, kStride}, cuda_i32);
            spec_decode_output.accept_len_cpu    = accept_len_cpu.clone().pin_memory();
            spec_decode_output.accept_tokens_cpu = torch::ones({kBatch, kStride}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
            spec_decode_output.transfer_done_event->record(cuda_graph::graphGetCurrentStream());

            MergedOutput draft_prefill_output;
            draft_prefill_output.sampler_output.token_ids = torch::ones({kBatch, kPropose}, cuda_i32);
            draft_prefill_output.model_output.all_hidden_states = hidden_cpu.to(torch::kCUDA);

            auto rej_evt   = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            auto draft_evt = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            rej_evt->record(cuda_graph::graphGetCurrentStream());
            draft_evt->record(cuda_graph::graphGetCurrentStream());

            std::list<GenerateStreamPtr> stream_list(streams.begin(), streams.end());
            // Build split-kernel reference BEFORE spec_bookkeeping_runner_ runs specUpdate
            // and mutates stream->kvCache(). Mirror preReserveMtpKvBlocks on pre-step phys/kern.
            ASSERT_TRUE(executor
                            .dispatchDecodeAsync(StreamGroups(stream_list),
                                                 spec_decode_output,
                                                 torch::Tensor(),
                                                 phys_gpu,
                                                 kern_gpu,
                                                 std::move(draft_prefill_output),
                                                 rej_evt,
                                                 draft_evt,
                                                 kPropose)
                            .ok());

            // Snapshot fused outputs immediately before worker's dispatchDecode mutates stream->kvCache().
            std::vector<torch::Tensor> fused_next_seq(kBatch);
            std::vector<torch::Tensor> fused_last_hidden(kBatch);
            std::vector<torch::Tensor> fused_phys_snap(kBatch);
            std::vector<torch::Tensor> fused_kern_snap(kBatch);
            for (int64_t b = 0; b < kBatch; ++b) {
                const auto st = streams[b]->getMtpAsyncDeviceState();
                ASSERT_TRUE(st.next_seq_len_gpu.defined());
                ASSERT_TRUE(st.last_hidden_states_gpu.defined());
                ASSERT_TRUE(st.next_kv_cache_block_id_gpu.defined());
                ASSERT_TRUE(st.next_kv_cache_kernel_block_id_gpu.defined());
                fused_next_seq[b]    = st.next_seq_len_gpu.cpu().clone();
                fused_last_hidden[b] = st.last_hidden_states_gpu.cpu().clone();
                fused_phys_snap[b]   = st.next_kv_cache_block_id_gpu.cpu().squeeze(1).clone();
                fused_kern_snap[b]   = st.next_kv_cache_kernel_block_id_gpu.cpu().squeeze(1).clone();
            }

            // Now let bookkeeping worker commit accept_vals[b] via real specUpdate.
            executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());

            // Verify fused kernel snapshot matches real KVCacheManager ground truth post-specUpdate
            // on every allocated block index across all FULL + LINEAR groups, and also verify exact
            // equivalence against split-kernel advanceLinearCacheBlockTable.
            std::vector<CacheGroupType> group_types;
            for (const auto& g : groups) {
                group_types.push_back(g.policy.group_type);
            }
            for (int64_t b = 0; b < kBatch; ++b) {
                EXPECT_EQ(fused_next_seq[b].item<int32_t>(), prev_seqs[b] + accept_vals[b]);
                const int64_t expected_row = b * kStride + (accept_vals[b] - 1);
                EXPECT_TRUE(torch::equal(fused_last_hidden[b].reshape({kHiddenSize}), hidden_cpu[expected_row]));

                for (int64_t g = 0; g < num_g; ++g) {
                    const auto& real_phys = streams[b]->kvCache().blocks(0, groups[g].tag);
                    const auto& real_kern = streams[b]->kvCache().kernelBlocks(0, groups[g].tag);
                    for (size_t c = 0; c < real_phys.size(); ++c) {
                        EXPECT_EQ(fused_phys_snap[b][g][static_cast<int64_t>(c)].item<int32_t>(), real_phys[c])
                            << "phys mismatch b=" << b << " g=" << g << " c=" << c;
                    }
                    for (size_t c = 0; c < real_kern.size(); ++c) {
                        EXPECT_EQ(fused_kern_snap[b][g][static_cast<int64_t>(c)].item<int32_t>(), real_kern[c])
                            << "kern mismatch b=" << b << " g=" << g << " c=" << c;
                    }
                }
            }

            // Also verify direct split-path parity against invokeMtpDispatchDecodePrepare when applying identical swaps.
            auto prev_t = torch::tensor(prev_seqs, cuda_i32);
            auto acc_t  = accept_len_cpu.to(cuda_i32);
            auto ref_p  = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(phys_gpu, prev_t, acc_t, group_types, 4);
            auto ref_k  = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(kern_gpu, prev_t, acc_t, group_types, 4);
            torch::Tensor out_seq = torch::empty({kBatch}, cuda_i32);
            torch::Tensor out_hid = torch::empty({kBatch, kHiddenSize}, hidden_cpu.options().device(torch::kCUDA));
            torch::Tensor out_dp  = torch::empty_like(phys_gpu);
            torch::Tensor out_dk  = torch::empty_like(kern_gpu);
            std::vector<mtp_device_kernels::DispatchStateRowDesc> rows(kBatch);
            for (int64_t b = 0; b < kBatch; ++b) {
                rows[b].host_prev_seq_len = prev_seqs[b];
            }
            uint64_t linear_group_mask = 0;
            for (size_t g = 0; g < group_types.size(); ++g) {
                if (group_types[g] == CacheGroupType::LINEAR) {
                    linear_group_mask |= (uint64_t{1} << g);
                }
            }
            mtp_device_kernels::invokeMtpDispatchDecodePrepare(rows,
                                                               accept_len_gpu,
                                                               hidden_cpu.to(torch::kCUDA),
                                                               kStride,
                                                               out_seq,
                                                               out_hid,
                                                               nullptr,
                                                               phys_gpu,
                                                               out_dp,
                                                               kern_gpu,
                                                               &out_dk,
                                                               {},
                                                               linear_group_mask,
                                                               /*seq_size_per_block=*/4,
                                                               &executor.pinned_scratch_);
            EXPECT_TRUE(torch::equal(out_seq.cpu(), prev_t.cpu() + acc_t.cpu()));
            EXPECT_TRUE(torch::equal(out_dp.cpu(), ref_p.cpu()));
            EXPECT_TRUE(torch::equal(out_dk.cpu(), ref_k.cpu()));
        }
    }
}

#if USING_CUDA
namespace {

class ScopedMtpEnvVar {
public:
    explicit ScopedMtpEnvVar(const char* name, const char* value): name_(name) {
        if (const char* old = std::getenv(name_)) {
            old_value_ = old;
        }
        if (value == nullptr) {
            ::unsetenv(name_);
        } else {
            ::setenv(name_, value, 1);
        }
    }

    ~ScopedMtpEnvVar() {
        if (old_value_.has_value()) {
            ::setenv(name_, old_value_->c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
    }

    ScopedMtpEnvVar(const ScopedMtpEnvVar&)            = delete;
    ScopedMtpEnvVar& operator=(const ScopedMtpEnvVar&) = delete;

private:
    const char*                name_;
    std::optional<std::string> old_value_;
};

class CountingFastTopKSampler: public spec::FastTopKSampler {
public:
    explicit CountingFastTopKSampler(torch::Tensor d2t_map = {}, bool materialize_all_probs = false):
        spec::FastTopKSampler(std::move(d2t_map), materialize_all_probs) {}

    spec::FastTopKSamplerOutput forward(const torch::Tensor& logits, int top_k = 1) override {
        ++forward_count_;
        return spec::FastTopKSampler::forward(logits, top_k);
    }

    size_t forwardCount() const {
        return forward_count_;
    }

    void resetCount() {
        forward_count_ = 0;
    }

private:
    size_t forward_count_ = 0;
};

struct RecordedBroadcastCall {
    std::vector<torch::Tensor> snapshots;
    int64_t                    root = -1;
    int                        mode = -1;
};

class BroadcastCollectives {
public:
    explicit BroadcastCollectives(
        std::function<void(const std::vector<torch::Tensor>&, int64_t, int)> on_broadcast = {}) {
        ops_ = py::module_::import("types").attr("ModuleType")("mtp_broadcast_test").cast<py::module_>();
        registerExecCtxOps(ops_);
        ops_.attr("register_comm_ops")(
            py::cpp_function([this, cb = std::move(on_broadcast)](
                                 const std::vector<torch::Tensor>& buffers, int64_t root, int mode) {
                RecordedBroadcastCall call;
                call.root = root;
                call.mode = mode;
                for (const auto& buf : buffers) {
                    call.snapshots.push_back(buf.is_cuda() ? buf.cpu().clone() : buf.clone());
                }
                calls_.push_back(std::move(call));
                if (cb) {
                    cb(buffers, root, mode);
                }
            }),
            py::cpp_function([](torch::Tensor status, int, int, py::object) { return torch::full_like(status, 1); }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected allgather"; }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected isend"; }),
            py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected irecv"; }));
    }

    ~BroadcastCollectives() {
        ops_.attr("clear_comm_ops")();
    }

    const std::vector<RecordedBroadcastCall>& calls() const {
        return calls_;
    }

    void clearCalls() {
        calls_.clear();
    }

private:
    py::module_                        ops_;
    std::vector<RecordedBroadcastCall> calls_;
};

}  // namespace

TEST_F(MtpExecutorTest, DraftDistributedArgmaxDefaultsAndEligibility) {
    MtpExecutorTestConfig cfg;
    cfg.tp_size     = 4;
    auto components = createMtpExecutorComponents(cfg);
    auto& exec      = *components.executor;
    EXPECT_TRUE(exec.draft_distributed_argmax_enabled_);
    EXPECT_TRUE(exec.opt_post_reject_broadcast_enabled_);

    GptModelInputs eligible;
    eligible.warmup          = false;
    eligible.is_fake_stream  = false;
    eligible.need_all_logits = false;
    eligible.skip_lm_head    = false;

    // Default test executor starts clean with custom sampler flags false.
    exec.has_custom_samplers_for_test_           = false;
    exec.has_custom_fast_topk_sampler_for_test_  = false;
    exec.warm_up_                                = false;
    EXPECT_TRUE(exec.allowDraftDistributedArgmax(eligible));

    exec.draft_distributed_argmax_enabled_ = false;
    EXPECT_FALSE(exec.allowDraftDistributedArgmax(eligible));
    exec.draft_distributed_argmax_enabled_ = true;

    exec.is_block_draft_ = true;
    EXPECT_FALSE(exec.allowDraftDistributedArgmax(eligible));
    exec.is_block_draft_ = false;

    exec.dspark_prefill_commit_only_ = true;
    EXPECT_FALSE(exec.allowDraftDistributedArgmax(eligible));
    exec.dspark_prefill_commit_only_ = false;

    exec.has_custom_samplers_for_test_ = true;
    EXPECT_FALSE(exec.allowDraftDistributedArgmax(eligible));
    exec.has_custom_samplers_for_test_ = false;

    exec.has_custom_fast_topk_sampler_for_test_ = true;
    EXPECT_FALSE(exec.allowDraftDistributedArgmax(eligible));
    exec.has_custom_fast_topk_sampler_for_test_ = false;

    exec.role_type_ = RoleType::PREFILL;
    EXPECT_FALSE(exec.allowDraftDistributedArgmax(eligible));
    exec.role_type_ = RoleType::DECODE;
    EXPECT_TRUE(exec.allowDraftDistributedArgmax(eligible));
    exec.role_type_ = RoleType::PDFUSION;

    exec.warm_up_ = true;
    EXPECT_FALSE(exec.allowDraftDistributedArgmax(eligible));
    exec.warm_up_ = false;

    {
        GptModelInputs m = eligible;
        m.warmup         = true;
        EXPECT_FALSE(exec.allowDraftDistributedArgmax(m));
    }
    {
        GptModelInputs m = eligible;
        m.is_fake_stream = true;
        EXPECT_FALSE(exec.allowDraftDistributedArgmax(m));
    }
    {
        GptModelInputs m  = eligible;
        m.need_all_logits = true;
        EXPECT_FALSE(exec.allowDraftDistributedArgmax(m));
    }
    {
        GptModelInputs m = eligible;
        m.skip_lm_head   = true;
        EXPECT_FALSE(exec.allowDraftDistributedArgmax(m));
    }
}

TEST_F(MtpExecutorTest, DraftDistributedArgmaxPrefillAndMultiStepDecodeParity) {
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    struct CycleResult {
        std::vector<int>     prefill_tokens;
        std::vector<int>     prefill_propose;
        std::vector<int>     prefill_propose_gpu;
        std::vector<int>     decode_tokens;
        std::vector<int>     decode_propose;
        std::vector<int>     decode_propose_gpu;
        std::vector<bool>    draft_prefill_prefer_flags;
        std::vector<bool>    draft_decode_prefer_flags;
        bool                 post_decode_loop_prefer_flag = false;
        std::optional<int>   captured_fast_topk_calls_without_fallback;
        std::vector<int32_t> captured_verify_tokens;
        bool                 prefill_point_mass_no_probs = false;
        bool                 decode_point_mass_no_probs  = false;
    };

    auto run_scenario = [&](bool enable_dist_argmax,
                            bool do_sample,
                            bool use_d2t_map,
                            bool inject_missing_token_ids_fallback,
                            bool force_need_all_logits_in_decode_loop) -> CycleResult {
        MtpExecutorTestConfig cfg;
        cfg.gen_num_per_cycle   = 4;
        cfg.vocab_size_override = 12;
        auto components         = createMtpExecutorComponents(cfg);
        components.executor->draft_distributed_argmax_enabled_ = enable_dist_argmax;
        components.model_config.max_seq_len = 64;
        components.model_config.vocab_size  = 12;

        // With d2t_map, draft vocab has 6 slots mapped into sparse target IDs in [0, 12).
        const auto          cuda_i64    = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
        const torch::Tensor d2t_map     = use_d2t_map ? torch::tensor({2, 5, 7, 9, 10, 11}, cuda_i64) : torch::Tensor();
        const int64_t       draft_vocab = use_d2t_map ? 6 : 12;

        auto  topk_sampler = std::make_unique<CountingFastTopKSampler>(d2t_map, /*materialize_all_probs=*/false);
        auto* raw_topk     = topk_sampler.get();
        auto  spec_sampler = std::make_unique<spec::SpeculativeSampler>(d2t_map, 4);
        auto  target_smp   = std::make_unique<Sampler>(SamplerInitParams{12, false});

        // Shared mutable device buffer simulating PyWrappedModel::dist_argmax_out_buf_ reuse across calls.
        auto shared_dist_buf = torch::empty({4}, cuda_i32);

        // Lazily populate token_ids inside forward_hook right before output_holder.get() so each call
        // sees prefer_distributed_argmax at forward time and sequential calls overwrite shared_dist_buf
        // just like PyWrappedModel::dist_argmax_out_buf_.
        auto bind_dist_token_ids_on_forward = [&](FakeModel* model, const GptModelInputs& inputs) {
            ASSERT_FALSE(model->output_holder.test_data.empty());
            auto& pending_out = model->output_holder.test_data.front();
            if (inputs.prefer_distributed_argmax && !inject_missing_token_ids_fallback) {
                auto top1 = torch::argmax(pending_out.logits, -1, /*keepdim=*/false).to(torch::kInt32);
                shared_dist_buf.narrow(0, 0, top1.numel()).copy_(top1);
                pending_out.token_ids = shared_dist_buf.narrow(0, 0, top1.numel()).view({top1.numel(), 1});
            } else {
                pending_out.token_ids = torch::Tensor();
            }
        };

        CycleResult res;

        // 1. Prefill step (bs = 2)
        auto make_seeded_context_stream = [&](const std::vector<int32_t>& ids) {
            auto query                             = std::make_shared<GenerateInput>();
            query->input_ids                       = torch::tensor(ids, torch::kInt32);
            query->generate_config                 = std::make_shared<GenerateConfig>();
            query->generate_config->do_sample      = do_sample;
            query->generate_config->top_k          = do_sample ? 4 : 1;
            query->generate_config->max_new_tokens = 32;
            query->generate_config->random_seed    = 42;
            return std::make_shared<NormalGenerateStream>(
                query, components.model_config, components.runtime_config, components.resource_context, nullptr);
        };
        auto s1 = make_seeded_context_stream({0, 1, 2, 3});
        auto s2 = make_seeded_context_stream({4, 5});

        components.fake_target_model->setSkipInputCheck(true);
        components.fake_draft_model->setSkipInputCheck(true);
        components.fake_draft_prefill_model->setSkipInputCheck(true);

        GptModelOutputs p_target_out;
        p_target_out.logits            = torch::full({2, 12}, -50.0f, cuda_f32);
        p_target_out.logits[0][3]      = 50.0f;
        p_target_out.logits[1][6]      = 50.0f;
        p_target_out.all_hidden_states = torch::arange(12, cuda_f32).reshape({6, 2}) * 0.01f;
        components.fake_target_model->setOutputs({p_target_out});

        GptModelOutputs p_draft_out;
        auto            p_draft_logits = torch::full({2, draft_vocab}, -50.0f, cuda_f32);
        p_draft_logits[0][1]           = 50.0f;  // -> target 5 (if d2t) or 1
        p_draft_logits[1][4]           = 50.0f;  // -> target 10 (if d2t) or 4
        p_draft_out.logits             = p_draft_logits;
        p_draft_out.all_hidden_states  = torch::arange(12, cuda_f32).reshape({6, 2}) * 0.02f;
        components.fake_draft_model->setOutputs({p_draft_out});

        setupFakeModelsWithRealSamplers(components.executor.get(),
                                        std::move(components.fake_target_model),
                                        std::move(components.fake_draft_model),
                                        std::move(topk_sampler),
                                        std::move(spec_sampler),
                                        std::move(target_smp),
                                        std::move(components.fake_draft_prefill_model));
        components.executor->d2t_map_                          = d2t_map;
        components.executor->has_custom_samplers_for_test_     = false;
        components.executor->has_custom_fast_topk_sampler_for_test_ = false;

        auto* raw_draft_model   = static_cast<FakeModel*>(components.executor->draft_model_.get());
        auto* raw_target_model  = static_cast<FakeModel*>(components.executor->model_.get());
        auto* raw_draft_prefill = static_cast<FakeModel*>(components.executor->sp_prefill_draft_model_.get());

        raw_draft_model->forward_hook = [&](GptModelInputs& inputs) {
            if (inputs.is_draft_extend || inputs.sequence_lengths.numel() == 0) {
                res.draft_prefill_prefer_flags.push_back(inputs.prefer_distributed_argmax);
            } else {
                res.draft_decode_prefer_flags.push_back(inputs.prefer_distributed_argmax);
            }
            bind_dist_token_ids_on_forward(raw_draft_model, inputs);
        };

        const auto prefill_status = components.executor->process(ScheduleOutput{{s1, s2}});
        EXPECT_TRUE(prefill_status.ok()) << prefill_status.ToString();
        if (!prefill_status.ok()) {
            return res;
        }
        // Overwrite shared dist buf after prefill to verify token isolation.
        shared_dist_buf.fill_(0);

        res.prefill_tokens = s1->getCompleteTokenIds()->completeTokenIdsVec(0);
        auto p2            = s2->getCompleteTokenIds()->completeTokenIdsVec(0);
        res.prefill_tokens.insert(res.prefill_tokens.end(), p2.begin(), p2.end());
        res.prefill_propose = toVec<int>(s1->getSPOutputBuffer()->tokens.cpu());
        auto pp2            = toVec<int>(s2->getSPOutputBuffer()->tokens.cpu());
        res.prefill_propose.insert(res.prefill_propose.end(), pp2.begin(), pp2.end());
        if (s1->getSPOutputBuffer()->propose_tokens_gpu.defined()) {
            res.prefill_propose_gpu = toVec<int>(s1->getSPOutputBuffer()->propose_tokens_gpu);
        }
        if (s2->getSPOutputBuffer()->propose_tokens_gpu.defined()) {
            auto pg2 = toVec<int>(s2->getSPOutputBuffer()->propose_tokens_gpu);
            res.prefill_propose_gpu.insert(res.prefill_propose_gpu.end(), pg2.begin(), pg2.end());
        }
        res.prefill_point_mass_no_probs = !s1->getSPOutputBuffer()->all_probs.defined();

        const size_t prefill_topk_calls = raw_topk->forwardCount();
        raw_topk->resetCount();

        // 2. Decode step (3 eager draft decode steps + verify + draft prefill on fake_draft_prefill_model)
        auto make_step_out = [&](int tok0, int tok1) {
            GptModelOutputs out;
            auto            logits = torch::full({2, draft_vocab}, -50.0f, cuda_f32);
            logits[0][tok0]        = 50.0f;
            logits[1][tok1]        = 50.0f;
            out.logits             = logits;
            out.all_hidden_states  = torch::arange(4, cuda_f32).reshape({2, 2}) * 0.05f;
            return out;
        };

        raw_draft_model->setOutputs({make_step_out(0, 2), make_step_out(3, 5), make_step_out(4, 1)});
        raw_draft_prefill->forward_hook = [&](GptModelInputs& inputs) {
            res.draft_prefill_prefer_flags.push_back(inputs.prefer_distributed_argmax);
            bind_dist_token_ids_on_forward(raw_draft_prefill, inputs);
        };
        raw_target_model->forward_hook = [&](GptModelInputs& inputs) {
            if (inputs.is_target_verify) {
                res.captured_verify_tokens = toVec<int32_t>(inputs.combo_tokens);
            }
        };

        GptModelOutputs d_target_out;
        d_target_out.logits            = torch::full({10, 12}, -50.0f, cuda_f32);
        const int t0                   = use_d2t_map ? 5 : 1;
        const int t1                   = use_d2t_map ? 2 : 0;
        const int t2                   = use_d2t_map ? 9 : 3;
        const int t3                   = use_d2t_map ? 10 : 4;
        const int u0                   = use_d2t_map ? 10 : 4;
        const int u2                   = 8;  // mismatch at step 1 against u1 (7 or 2) -> accept_len = 2
        // Stream 0 accepts all 4 draft tokens + bonus 7 (accept_len = 5);
        // Stream 1 accepts draft[0] (u0) and rejects at draft[1] -> correction token 8 (accept_len = 2).
        d_target_out.logits[0][t0]     = 50.0f;
        d_target_out.logits[1][t1]     = 50.0f;
        d_target_out.logits[2][t2]     = 50.0f;
        d_target_out.logits[3][t3]     = 50.0f;
        d_target_out.logits[4][7]      = 50.0f;
        d_target_out.logits[5][u0]     = 50.0f;
        d_target_out.logits[6][u2]     = 50.0f;
        d_target_out.logits[7][0]      = 50.0f;
        d_target_out.logits[8][0]      = 50.0f;
        d_target_out.logits[9][0]      = 50.0f;
        d_target_out.all_hidden_states = torch::arange(20, cuda_f32).reshape({10, 2}) * 0.03f;
        raw_target_model->setOutputs({d_target_out});

        GptModelOutputs d_prefill_out;
        auto            dp_logits = torch::full({2, draft_vocab}, -50.0f, cuda_f32);
        dp_logits[0][2]           = 50.0f;
        dp_logits[1][3]           = 50.0f;
        d_prefill_out.logits            = dp_logits;
        d_prefill_out.all_hidden_states = torch::arange(20, cuda_f32).reshape({10, 2}) * 0.04f;
        raw_draft_prefill->setOutputs({d_prefill_out});

        if (force_need_all_logits_in_decode_loop) {
            // Directly verify draftModelDecode preserves caller flag & honors need_all_logits=true.
            GptModelInputs loop_input;
            loop_input.combo_tokens              = torch::tensor({t0, u0}, cuda_i32);
            loop_input.input_lengths             = torch::tensor({5, 3}, cuda_i32);
            loop_input.prefix_lengths            = torch::tensor({4, 2}, cuda_i32);
            loop_input.sequence_lengths          = torch::tensor({5, 3}, cuda_i32);
            loop_input.lm_output_indexes         = torch::tensor({0, 1}, cuda_i32);
            loop_input.last_hidden_states        = torch::zeros({2, 2}, cuda_f32);
            loop_input.combo_position_ids        = torch::tensor({4, 2}, cuda_i32);
            loop_input.need_all_logits           = true;
            loop_input.prefer_distributed_argmax = false;

            std::list<GenerateStreamPtr> streams{s1, s2};
            StreamGroups                 sg(streams);
            std::vector<torch::Tensor>   probs_list;
            torch::Tensor                spec_toks;
            int64_t                      mf_us = 0;
            components.executor->draftModelDecode(
                loop_input, sg, probs_list, spec_toks, mf_us, /*active_propose_step=*/4);
            res.post_decode_loop_prefer_flag              = loop_input.prefer_distributed_argmax;
            res.captured_fast_topk_calls_without_fallback = static_cast<int>(raw_topk->forwardCount());
            return res;
        }

        const auto decode_status = components.executor->process(ScheduleOutput{{s1, s2}});
        EXPECT_TRUE(decode_status.ok()) << decode_status.ToString();
        if (!decode_status.ok()) {
            return res;
        }
        // Mutating shared dist buffer after decode must leave dispatched tokens unaffected.
        shared_dist_buf.fill_(11);

        res.decode_tokens = s1->getCompleteTokenIds()->completeTokenIdsVec(0);
        auto d2           = s2->getCompleteTokenIds()->completeTokenIdsVec(0);
        res.decode_tokens.insert(res.decode_tokens.end(), d2.begin(), d2.end());
        res.decode_propose = toVec<int>(s1->getSPOutputBuffer()->tokens.cpu());
        auto dp2           = toVec<int>(s2->getSPOutputBuffer()->tokens.cpu());
        res.decode_propose.insert(res.decode_propose.end(), dp2.begin(), dp2.end());
        if (s1->getSPOutputBuffer()->propose_tokens_gpu.defined()) {
            res.decode_propose_gpu = toVec<int>(s1->getSPOutputBuffer()->propose_tokens_gpu);
        }
        if (s2->getSPOutputBuffer()->propose_tokens_gpu.defined()) {
            auto dg2 = toVec<int>(s2->getSPOutputBuffer()->propose_tokens_gpu);
            res.decode_propose_gpu.insert(res.decode_propose_gpu.end(), dg2.begin(), dg2.end());
        }
        res.decode_point_mass_no_probs                = !s1->getSPOutputBuffer()->all_probs.defined();
        res.captured_fast_topk_calls_without_fallback = static_cast<int>(prefill_topk_calls + raw_topk->forwardCount());
        return res;
    };

    // Parity matrix: greedy & stochastic target, with & without pruned d2t_map_.
    for (bool do_sample : {false, true}) {
        for (bool use_d2t : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "do_sample=" << do_sample << " use_d2t=" << use_d2t);
            const auto baseline = run_scenario(
                /*enable_env=*/false, do_sample, use_d2t, /*fallback=*/false, /*need_all_logits=*/false);
            const auto dist = run_scenario(
                /*enable_env=*/true, do_sample, use_d2t, /*fallback=*/false, /*need_all_logits=*/false);

            EXPECT_EQ(dist.prefill_tokens, baseline.prefill_tokens);
            EXPECT_EQ(dist.prefill_propose, baseline.prefill_propose);
            EXPECT_EQ(dist.prefill_propose_gpu, baseline.prefill_propose_gpu);
            EXPECT_EQ(dist.captured_verify_tokens, baseline.captured_verify_tokens);
            EXPECT_EQ(dist.decode_tokens, baseline.decode_tokens);
            EXPECT_EQ(dist.decode_propose, baseline.decode_propose);
            EXPECT_EQ(dist.decode_propose_gpu, baseline.decode_propose_gpu);

            EXPECT_EQ(baseline.draft_prefill_prefer_flags, (std::vector<bool>{false, false}));
            EXPECT_EQ(baseline.draft_decode_prefer_flags, (std::vector<bool>{false, false, false}));
            EXPECT_EQ(baseline.captured_fast_topk_calls_without_fallback, 5);

            EXPECT_EQ(dist.draft_prefill_prefer_flags, (std::vector<bool>{true, true}));
            EXPECT_EQ(dist.draft_decode_prefer_flags, (std::vector<bool>{true, true, true}));
            EXPECT_EQ(dist.captured_fast_topk_calls_without_fallback, 0);
            EXPECT_TRUE(dist.prefill_point_mass_no_probs);
            EXPECT_TRUE(dist.decode_point_mass_no_probs);
        }
    }

    // Fallback parity: env=1 when model leaves token_ids undefined cleanly executes FastTopKSampler.
    const auto baseline_nd = run_scenario(false, false, true, false, false);
    const auto fallback_nd = run_scenario(true, false, true, /*inject_missing_token_ids_fallback=*/true, false);
    EXPECT_EQ(fallback_nd.decode_tokens, baseline_nd.decode_tokens);
    EXPECT_EQ(fallback_nd.decode_propose, baseline_nd.decode_propose);
    EXPECT_EQ(fallback_nd.decode_propose_gpu, baseline_nd.decode_propose_gpu);
    EXPECT_EQ(fallback_nd.captured_fast_topk_calls_without_fallback, 5);

    // need_all_logits=true suppresses prefer_distributed_argmax inside draftModelDecode and preserves caller flag.
    const auto need_all = run_scenario(true, false, false, false, /*force_need_all_logits_in_decode_loop=*/true);
    EXPECT_EQ(need_all.draft_decode_prefer_flags, (std::vector<bool>{false, false, false}));
    EXPECT_FALSE(need_all.post_decode_loop_prefer_flag);
    EXPECT_EQ(need_all.captured_fast_topk_calls_without_fallback, 3);
}

class MtpExecutorBroadcastTest: public MtpExecutorTest {
public:
    static void SetUpTestSuite() {
        EmbeddedPythonRuntime::ensureInitialized();
    }
};

TEST_F(MtpExecutorBroadcastTest, PostRejectBroadcastOptimizationModesAndCollectives) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    // 1. Direct syncDraftPrefillAfterVerify verification across bs = {1, 4, 8} and rank 0 <-> rank 1 parity.
    for (int64_t bs : {1, 4, 8}) {
        SCOPED_TRACE(::testing::Message() << "bs=" << bs);
        const int64_t verify_width = 5;
        const int64_t total_tokens = bs * verify_width;

        std::vector<int32_t> accept_vec(bs);
        std::vector<int32_t> expected_lm_idx(bs);
        for (int64_t b = 0; b < bs; ++b) {
            accept_vec[b]      = static_cast<int32_t>((b % verify_width) + 1);
            expected_lm_idx[b] = static_cast<int32_t>(b * verify_width + accept_vec[b] - 1);
        }
        auto rank0_tokens = torch::arange(100, 100 + total_tokens, cuda_i32);
        auto rank0_hidden = torch::arange(total_tokens * 4, cuda_f32).reshape({total_tokens, 4});
        auto rank0_lm_idx = torch::tensor(expected_lm_idx, cuda_i32);
        auto accept_len   = torch::tensor(accept_vec, cuda_i32);

        ParallelismConfig pcfg0;
        pcfg0.tp_size = 4;
        pcfg0.tp_rank = 0;
        pcfg0.pp_size = 1;
        ParallelismConfig pcfg1 = pcfg0;
        pcfg1.tp_rank           = 2;

        // 1a. Baseline (=0): 3 broadcasts (combo_tokens, last_hidden_states, lm_output_indexes).
        {
            GptModelInputs rank0_in;
            rank0_in.combo_tokens       = rank0_tokens.clone();
            rank0_in.last_hidden_states = rank0_hidden.clone();
            rank0_in.lm_output_indexes  = rank0_lm_idx.clone();

            BroadcastCollectives               collectives;
            mtp::PostRejectionSyncOptions opts;
            opts.optimize_broadcasts = false;
            opts.verify_width        = verify_width;
            opts.accept_len          = accept_len;
            opts.accept_len_synced   = true;
            mtp::syncDraftPrefillAfterVerify(rank0_in, mtp::DraftInputLayout::FIXED_WIDTH, pcfg0, opts);

            ASSERT_EQ(collectives.calls().size(), 3u);
            EXPECT_EQ(collectives.calls()[0].snapshots[0].numel(), total_tokens);
            EXPECT_EQ(collectives.calls()[1].snapshots[0].numel(), total_tokens * 4);
            EXPECT_EQ(collectives.calls()[2].snapshots[0].numel(), bs);
        }

        // 1b. Optimized (=1) + accept_len_synced=true: 1 broadcast (combo_tokens only);
        // rank > 0 computes lm_output_indexes locally.
        {
            GptModelInputs rank0_in;
            rank0_in.combo_tokens       = rank0_tokens.clone();
            rank0_in.last_hidden_states = rank0_hidden.clone();
            rank0_in.lm_output_indexes  = rank0_lm_idx.clone();

            std::vector<torch::Tensor> rank0_broadcast_payloads;
            {
                BroadcastCollectives collectives(
                    [&](const std::vector<torch::Tensor>& bufs, int64_t root, int mode) {
                        EXPECT_EQ(root, 0);
                        EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                        ASSERT_EQ(bufs.size(), 1u);
                        rank0_broadcast_payloads.push_back(bufs[0].clone());
                    });
                mtp::PostRejectionSyncOptions opts;
                opts.optimize_broadcasts = true;
                opts.verify_width        = verify_width;
                opts.accept_len          = accept_len;
                opts.accept_len_synced   = true;
                mtp::syncDraftPrefillAfterVerify(rank0_in, mtp::DraftInputLayout::FIXED_WIDTH, pcfg0, opts);
                ASSERT_EQ(collectives.calls().size(), 1u);
            }

            // Simulate non-root TP rank starting with stale combo_tokens / zeroed lm_output_indexes
            // while holding replicated local last_hidden_states and synced accept_len.
            GptModelInputs rank_peer_in;
            rank_peer_in.combo_tokens       = torch::full({total_tokens}, -7, cuda_i32);
            rank_peer_in.last_hidden_states = rank0_hidden.clone();
            rank_peer_in.lm_output_indexes  = torch::full({bs}, -9, cuda_i32);
            size_t replay_idx               = 0;
            {
                BroadcastCollectives peer_collectives(
                    [&](const std::vector<torch::Tensor>& bufs, int64_t root, int mode) {
                        EXPECT_EQ(root, 0);
                        EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                        ASSERT_EQ(bufs.size(), 1u);
                        ASSERT_LT(replay_idx, rank0_broadcast_payloads.size());
                        bufs[0].copy_(rank0_broadcast_payloads[replay_idx++]);
                    });
                mtp::PostRejectionSyncOptions opts;
                opts.optimize_broadcasts = true;
                opts.verify_width        = verify_width;
                opts.accept_len          = accept_len.clone();
                opts.accept_len_synced   = true;
                mtp::syncDraftPrefillAfterVerify(rank_peer_in, mtp::DraftInputLayout::FIXED_WIDTH, pcfg1, opts);
                EXPECT_EQ(peer_collectives.calls().size(), 1u);
            }

            EXPECT_EQ(toVec<int32_t>(rank_peer_in.combo_tokens), toVec<int32_t>(rank0_in.combo_tokens));
            EXPECT_EQ(toVec<int32_t>(rank_peer_in.lm_output_indexes), expected_lm_idx);
            EXPECT_TRUE(torch::equal(rank_peer_in.last_hidden_states.cpu(), rank0_in.last_hidden_states.cpu()));
        }

        // 1c. Optimized (=1) + accept_len_synced=false: 1 packed broadcast (combo_tokens + lm_output_indexes).
        {
            GptModelInputs rank0_in;
            // Non-contiguous slices test contiguous packing/unpacking behavior as well.
            auto tokens_backing         = torch::stack({rank0_tokens, rank0_tokens + 1000}, 1);
            rank0_in.combo_tokens       = tokens_backing.select(1, 0);
            rank0_in.last_hidden_states = rank0_hidden.clone();
            rank0_in.lm_output_indexes  = rank0_lm_idx.clone();
            ASSERT_FALSE(rank0_in.combo_tokens.is_contiguous());

            std::vector<torch::Tensor> rank0_broadcast_payloads;
            {
                BroadcastCollectives collectives(
                    [&](const std::vector<torch::Tensor>& bufs, int64_t root, int mode) {
                        EXPECT_EQ(root, 0);
                        EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                        ASSERT_EQ(bufs.size(), 1u);
                        rank0_broadcast_payloads.push_back(bufs[0].clone());
                    });
                mtp::PostRejectionSyncOptions opts;
                opts.optimize_broadcasts = true;
                opts.verify_width        = verify_width;
                opts.accept_len_synced   = false;
                mtp::syncDraftPrefillAfterVerify(rank0_in, mtp::DraftInputLayout::FIXED_WIDTH, pcfg0, opts);
                ASSERT_EQ(collectives.calls().size(), 1u);
                EXPECT_EQ(collectives.calls()[0].snapshots[0].numel(), total_tokens + bs);
            }

            GptModelInputs rank_peer_in;
            rank_peer_in.combo_tokens       = torch::full({total_tokens}, -7, cuda_i32);
            rank_peer_in.last_hidden_states = rank0_hidden.clone();
            rank_peer_in.lm_output_indexes  = torch::full({bs}, -9, cuda_i32);
            size_t replay_idx               = 0;
            {
                BroadcastCollectives peer_collectives(
                    [&](const std::vector<torch::Tensor>& bufs, int64_t root, int mode) {
                        EXPECT_EQ(root, 0);
                        EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                        ASSERT_EQ(bufs.size(), 1u);
                        ASSERT_LT(replay_idx, rank0_broadcast_payloads.size());
                        bufs[0].copy_(rank0_broadcast_payloads[replay_idx++]);
                    });
                mtp::PostRejectionSyncOptions opts;
                opts.optimize_broadcasts = true;
                opts.verify_width        = verify_width;
                opts.accept_len_synced   = false;
                mtp::syncDraftPrefillAfterVerify(rank_peer_in, mtp::DraftInputLayout::FIXED_WIDTH, pcfg1, opts);
                EXPECT_EQ(peer_collectives.calls().size(), 1u);
            }

            EXPECT_EQ(toVec<int32_t>(rank_peer_in.combo_tokens), toVec<int32_t>(rank0_tokens));
            EXPECT_EQ(toVec<int32_t>(rank_peer_in.lm_output_indexes), expected_lm_idx);
            EXPECT_TRUE(torch::equal(rank_peer_in.last_hidden_states.cpu(), rank0_in.last_hidden_states.cpu()));
        }
    }

    // 2. Safety fallbacks when optimize_broadcasts=true: pp_size>1, prefill_cp enabled, is_fake_stream, and COMPACT.
    {
        GptModelInputs base_in;
        base_in.combo_tokens       = torch::tensor({1, 2, 3, 4}, cuda_i32);
        base_in.last_hidden_states = torch::arange(8, cuda_f32).reshape({4, 2});
        base_in.lm_output_indexes  = torch::tensor({1, 3}, cuda_i32);
        base_in.input_lengths      = torch::tensor({2, 2}, torch::kInt32);
        base_in.prefix_lengths     = torch::tensor({0, 0}, torch::kInt32);
        base_in.combo_position_ids = torch::tensor({0, 1, 0, 1}, cuda_i32);

        auto expect_baseline_three_broadcasts = [&](const ParallelismConfig& pcfg, bool fake_stream) {
            GptModelInputs                in = base_in;
            BroadcastCollectives          collectives;
            mtp::PostRejectionSyncOptions opts;
            opts.optimize_broadcasts = true;
            opts.is_fake_stream      = fake_stream;
            mtp::syncDraftPrefillAfterVerify(in, mtp::DraftInputLayout::FIXED_WIDTH, pcfg, opts);
            EXPECT_EQ(collectives.calls().size(), 3u);
        };

        ParallelismConfig pp_cfg;
        pp_cfg.tp_size = 2;
        pp_cfg.pp_size = 2;
        expect_baseline_three_broadcasts(pp_cfg, /*fake_stream=*/false);

        ParallelismConfig cp_cfg;
        cp_cfg.tp_size                  = 2;
        cp_cfg.pp_size                  = 1;
        cp_cfg.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
        expect_baseline_three_broadcasts(cp_cfg, /*fake_stream=*/false);

        ParallelismConfig tp_cfg;
        tp_cfg.tp_size = 2;
        tp_cfg.pp_size = 1;
        expect_baseline_three_broadcasts(tp_cfg, /*fake_stream=*/true);

        // COMPACT falls back to tpSyncModelInputs regardless of optimize_broadcasts.
        {
            GptModelInputs       in = base_in;
            BroadcastCollectives collectives;
            mtp::PostRejectionSyncOptions opts;
            opts.optimize_broadcasts = true;
            mtp::syncDraftPrefillAfterVerify(in, mtp::DraftInputLayout::COMPACT, tp_cfg, opts);
            EXPECT_GT(collectives.calls().size(), 1u);
        }
    }

    // 3. End-to-end MtpExecutor::decodeStep collective count verification (tp_size=2, false vs true, hooks).
    auto run_decode_post_reject_check = [&](bool opt_enabled, bool with_commit_hooks) {
        ScopedMtpEnvVar env_async_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1");

        MtpExecutorTestConfig cfg;
        cfg.tp_size             = 2;
        cfg.gen_num_per_cycle   = 3;
        cfg.vocab_size_override = 8;
        auto components         = createMtpExecutorComponents(cfg);
        components.executor->force_async_device_state_for_test_ = true;
        components.executor->force_stream_async_for_test_      = false;
        components.executor->opt_post_reject_broadcast_enabled_ = opt_enabled;
        components.model_config.max_seq_len                    = 64;
        components.model_config.vocab_size                     = 8;

        StreamSpecUpdateInfo upd{
            torch::tensor({{1}}, torch::kInt32),
            1,
            torch::tensor({2}, torch::kInt32),
            torch::tensor({{0.01f, 0.02f}}),
            torch::Tensor(),
        };
        auto stream = createDecodeStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}, upd);
        stream->generateConfig()->do_sample      = false;
        stream->generateConfig()->max_new_tokens = 32;

        components.fake_target_model->setSkipInputCheck(true);
        components.fake_draft_model->setSkipInputCheck(true);
        components.fake_draft_prefill_model->setSkipInputCheck(true);

        if (with_commit_hooks) {
            components.fake_target_model->enableSpeculativeTargetCommit();
            components.fake_target_model->host_status_reducer = [](bool ok) -> std::optional<bool> {
                return ok;
            };
        }

        BroadcastCollectives collectives;
        size_t               bcasts_after_verify = 0;
        size_t               post_reject_bcasts  = 0;
        std::vector<int64_t> post_reject_bcast_numels;
        GptModelInputs       captured_draft_prefill_in;

        auto make_draft_step = [&](int tok) {
            GptModelOutputs out;
            out.logits            = torch::zeros({1, 8}, cuda_f32);
            out.logits[0][tok]    = 10.0f;
            out.all_hidden_states = torch::tensor({{0.1f, 0.2f}}, cuda_f32);
            return out;
        };
        components.fake_draft_model->setOutputs({make_draft_step(3), make_draft_step(4)});

        GptModelOutputs verify_out;
        verify_out.logits            = torch::zeros({4, 8}, cuda_f32);
        verify_out.logits[0][2]      = 10.0f;  // match draft[0] = 2
        verify_out.logits[1][5]      = 10.0f;  // mismatch against draft[1] = 3 -> accept_len = 2
        verify_out.logits[2][0]      = 10.0f;
        verify_out.logits[3][0]      = 10.0f;
        verify_out.all_hidden_states = torch::arange(8, cuda_f32).reshape({4, 2}) * 0.1f;
        components.fake_target_model->setOutputs({verify_out});
        components.fake_target_model->forward_hook = [&](GptModelInputs& inputs) {
            if (inputs.is_target_verify) {
                bcasts_after_verify = collectives.calls().size();
            }
        };

        GptModelOutputs dp_out;
        dp_out.logits            = torch::zeros({1, 8}, cuda_f32);
        dp_out.logits[0][6]      = 10.0f;
        dp_out.all_hidden_states = torch::arange(8, cuda_f32).reshape({4, 2}) * 0.2f;
        components.fake_draft_prefill_model->setOutputs({dp_out});
        components.fake_draft_prefill_model->forward_hook = [&](GptModelInputs& inputs) {
            captured_draft_prefill_in = inputs;
            post_reject_bcasts        = collectives.calls().size() - bcasts_after_verify;
            for (size_t i = bcasts_after_verify; i < collectives.calls().size(); ++i) {
                for (const auto& snap : collectives.calls()[i].snapshots) {
                    post_reject_bcast_numels.push_back(snap.numel());
                }
            }
        };

        setupFakeModelsWithRealSamplers(components.executor.get(),
                                        std::move(components.fake_target_model),
                                        std::move(components.fake_draft_model),
                                        std::make_unique<spec::FastTopKSampler>(),
                                        std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), 3),
                                        std::make_unique<Sampler>(SamplerInitParams{8, false}),
                                        std::move(components.fake_draft_prefill_model));
        components.executor->has_custom_samplers_for_test_          = false;
        components.executor->has_custom_fast_topk_sampler_for_test_ = false;

        const auto status = components.executor->process(ScheduleOutput{{stream}});
        EXPECT_TRUE(status.ok()) << status.ToString();
        if (!status.ok()) {
            return std::make_pair(post_reject_bcasts, post_reject_bcast_numels);
        }
        EXPECT_EQ(toVec<int32_t>(captured_draft_prefill_in.combo_tokens), (std::vector<int32_t>{2, 5, 0, 0}));
        EXPECT_EQ(toVec<int32_t>(captured_draft_prefill_in.lm_output_indexes), (std::vector<int32_t>{1}));
        EXPECT_TRUE(torch::equal(captured_draft_prefill_in.last_hidden_states.cpu(),
                                 verify_out.all_hidden_states.cpu()));
        return std::make_pair(post_reject_bcasts, post_reject_bcast_numels);
    };

    const auto [b0_no_hook, numels0_no_hook] = run_decode_post_reject_check(/*opt=*/false, /*hooks=*/false);
    const auto [b1_no_hook, numels1_no_hook] = run_decode_post_reject_check(/*opt=*/true, /*hooks=*/false);
    const auto [b0_hooks, numels0_hooks]     = run_decode_post_reject_check(/*opt=*/false, /*hooks=*/true);
    const auto [b1_hooks, numels1_hooks]     = run_decode_post_reject_check(/*opt=*/true, /*hooks=*/true);

    // Without commit hooks: 3 post-reject broadcasts ([4 tokens, 8 hiddens, 1 index]) -> 1 packed broadcast ([5 ints]).
    EXPECT_EQ(b0_no_hook, 3u);
    EXPECT_EQ(numels0_no_hook, (std::vector<int64_t>{4, 8, 1}));
    EXPECT_EQ(b1_no_hook, 1u);
    EXPECT_EQ(numels1_no_hook, (std::vector<int64_t>{5}));

    // With commit hooks: accept_len broadcast [1] + baseline 3 ([4, 8, 1]) vs optimized 1 ([4] combo_tokens only).
    EXPECT_EQ(b0_hooks, 4u);
    EXPECT_EQ(numels0_hooks, (std::vector<int64_t>{1, 4, 8, 1}));
    EXPECT_EQ(b1_hooks, 2u);
    EXPECT_EQ(numels1_hooks, (std::vector<int64_t>{1, 4}));
}
#endif

}  // namespace rtp_llm
