#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <pybind11/embed.h>
#include <thread>
#include "torch/all.h"
#include "gtest/gtest.h"
#include "kmonitor/client/core/MetricsRecord.h"

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/models/logits_processor/BaseLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/SamplingRows.h"
#include "rtp_llm/cpp/normal_engine/HiddenStateCapturePolicy.h"
#include "rtp_llm/cpp/utils/DecodePublicationTest.h"
#include "autil/EnvUtil.h"

#define private public
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#if USING_CUDA
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include <ATen/cuda/CUDAContext.h>
#endif

namespace rtp_llm {

using namespace std;
namespace spec = speculative;

#if USING_CUDA
namespace {

// Hold only a CUDA stream's completion event, without an SM spin kernel. The
// watchdog bounds a regression that calls synchronize() instead of query().
class ScopedMetricsStreamGate {
public:
    explicit ScopedMetricsStreamGate(cuda_graph::GraphStream stream): state_(std::make_shared<State>()) {
        auto*      callback_state = new std::shared_ptr<State>(state_);
        const auto status         = cudaLaunchHostFunc(
            stream.stream(),
            [](void* opaque) {
                std::unique_ptr<std::shared_ptr<State>> owner(static_cast<std::shared_ptr<State>*>(opaque));
                auto&                                   state = **owner;
                std::unique_lock<std::mutex>            lock(state.mutex);
                if (!state.cv.wait_for(lock, std::chrono::seconds(5), [&] { return state.released; })) {
                    state.timed_out.store(true);
                }
            },
            callback_state);
        if (status != cudaSuccess) {
            delete callback_state;
            throw std::runtime_error(cudaGetErrorString(status));
        }
    }

    ~ScopedMetricsStreamGate() {
        release();
    }

    void release() {
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            state_->released = true;
        }
        state_->cv.notify_all();
    }

    bool timedOut() const {
        return state_->timed_out.load();
    }

    // Inspect worker-owned host state only while the watchdog still prevents the real worker from updating it.
    bool checkAndRelease(const std::function<void()>& inspect) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->timed_out || state_->released) {
            return false;
        }
        inspect();
        state_->released = true;
        state_->cv.notify_all();
        return true;
    }

private:
    struct State {
        std::mutex              mutex;
        std::condition_variable cv;
        bool                    released = false;
        std::atomic<bool>       timed_out{false};
    };
    std::shared_ptr<State> state_;
};

}  // namespace
#endif

TEST(MtpExecutorPolicyTest, DraftInitKeepsEplbDisabled) {
    py::scoped_interpreter interpreter;
    EngineInitParams       base_params;
    py::dict               py_model;
    base_params.eplb_config.eplb_mode                    = EplbMode::ALL;
    base_params.eplb_config.redundant_expert             = 32;
    base_params.eplb_config.eplb_metrics_report_interval = 4;
    ModelConfig                  draft_model_config;
    ProposeModelEngineInitParams params(1, SP_TYPE_VANILLA, 3, draft_model_config, base_params, Weights{}, py_model);

    const auto& draft = params.getEngineInitParams();
    EXPECT_TRUE(draft.py_model.is(py_model));
    EXPECT_TRUE(draft.weight_manager.is_none());
    EXPECT_EQ(draft.eplb_config.eplb_mode, EplbMode::NONE);
    EXPECT_EQ(draft.eplb_config.redundant_expert, 0);
    EXPECT_EQ(draft.eplb_config.eplb_metrics_report_interval, 0);
    EXPECT_EQ(base_params.eplb_config.eplb_mode, EplbMode::ALL);
    EXPECT_EQ(base_params.eplb_config.redundant_expert, 32);
    EXPECT_EQ(base_params.eplb_config.eplb_metrics_report_interval, 4);
}

TEST(MtpExecutorPolicyTest, DSparkPrefillCPRequiresPrefillRole) {
    PrefillCPConfig prefill_cp_config;
    prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_TRUE(MtpExecutor::dsparkPrefillCPRoleIsValid(prefill_cp_config, RoleType::PREFILL));

    PrefillCPConfig decode_cp_config;
    decode_cp_config.method = CPRotateMethod::PREFILL_CP;
    EXPECT_FALSE(decode_cp_config.is_enabled());
    EXPECT_TRUE(MtpExecutor::dsparkPrefillCPRoleIsValid(decode_cp_config, RoleType::DECODE));

    // A split-enabled decode/colocated engine would conflate the two roles:
    // its proposal block would be fed through the prefill CP splitter.
    decode_cp_config.method = CPRotateMethod::ALL_GATHER;
    EXPECT_FALSE(MtpExecutor::dsparkPrefillCPRoleIsValid(decode_cp_config, RoleType::DECODE));
    EXPECT_FALSE(MtpExecutor::dsparkPrefillCPRoleIsValid(decode_cp_config, RoleType::PDFUSION));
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

TEST(MtpExecutorPolicyTest, CpRestoreSnapshotOwnsMutableHostInput) {
    auto         input_lengths = torch::tensor({3683}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
    TensorHolder holder;
    auto         snapshot = MtpExecutor::snapshotMutableHostInput(input_lengths, holder);

    ASSERT_FALSE(snapshot.is_cuda());
    ASSERT_TRUE(snapshot.is_pinned());
    ASSERT_EQ(holder.tensors.size(), 1);
    ASSERT_TRUE(holder.tensors.front().is_pinned());
    ASSERT_NE(holder.tensors.front().data_ptr(), input_lengths.data_ptr());
    input_lengths.fill_(922);
    EXPECT_EQ(holder.tensors.front().item<int32_t>(), 3683);
    EXPECT_EQ(snapshot.item<int32_t>(), 3683);

    auto device_input    = input_lengths.to(torch::kCUDA);
    auto device_snapshot = MtpExecutor::snapshotMutableHostInput(device_input, holder);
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

TEST(MtpExecutorPolicyTest, V41DecodeReservationKeepsGenericAndPrefillPolicies) {
    EXPECT_TRUE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::DECODE, 1, false));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::PREFILL, 1, false));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::DECODE, 4, false));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v41", RoleType::DECODE, 1, true));
    EXPECT_FALSE(MtpExecutor::v41AsyncCacheReservationAllowed("deepseek_v4", RoleType::DECODE, 1, false));

    auto transfer = std::make_shared<torch::Event>(torch::kCUDA);
    auto commit   = std::make_shared<torch::Event>(torch::kCUDA);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(true, transfer, commit), commit);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(false, transfer, commit), transfer);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(false, transfer, nullptr), transfer);
    EXPECT_ANY_THROW(MtpExecutor::bookkeepingReadyEvent(true, transfer, nullptr));
    // Publication also needs the final draft even with device reservation off.
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(false, transfer, commit, true), commit);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(true, transfer, commit, true), commit);
    EXPECT_ANY_THROW(MtpExecutor::bookkeepingReadyEvent(false, transfer, nullptr, true));
    // Prefill/toggle-off keep the original selection, including a missing draft.
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(false, transfer, commit, false), transfer);
    EXPECT_EQ(MtpExecutor::bookkeepingReadyEvent(false, transfer, nullptr, false), transfer);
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

struct MtpExecutorTestConfig {
    size_t  max_seq_len            = 2048;
    size_t  vocab_size             = 4;
    size_t  num_layers             = 1;
    size_t  gen_num_per_cycle      = 4;
    size_t  vocab_size_override    = 0;  // 0 means use vocab_size
    int64_t mm_position_ids_style  = 0;
    int     position_id_len_factor = 1;

    SpeculativeType sp_type              = SP_TYPE_MTP;
    int64_t         dspark_mask_token_id = -1;
    RoleType        role_type            = RoleType::PDFUSION;
    int64_t               dspark_ngram_width   = 0;
    std::optional<double> packed_dspark_budget;
    std::vector<int64_t>  dspark_draft_rows_by_batch;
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

    FakeModel(const GptModelInitParams& params) {
        weights_  = params.weights;
        model_id_ = params.model_id;
    }

    GptModelOutputs forward(const GptModelInputs& inputs) override {
        if (!skip_input_check_) {
            checkInputs(inputs);
        }
        if (!expected_target_verify_.empty()) {
            EXPECT_EQ(inputs.is_target_verify, expected_target_verify_.front());
            expected_target_verify_.pop();
        }
        if (forward_trace_ != nullptr) {
            forward_trace_->push_back(forward_trace_label_);
        }
        if (post_forward_combo_tokens_.defined()) {
            auto& mutable_inputs        = const_cast<GptModelInputs&>(inputs);
            mutable_inputs.combo_tokens = post_forward_combo_tokens_;
            mutable_inputs.input_lengths.copy_(post_forward_input_lengths_);
        }
        ++forward_count_;
        recordEvent("forward");
        if (forward_observer_) {
            forward_observer_();
        }
        return output_holder.get();
    }

    size_t forwardCount() const {
        return forward_count_;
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
        if (expected_inputs.kv_cache_block_id.defined()) {
            checkTensorField("physical pages", inputs.kv_cache_block_id, expected_inputs.kv_cache_block_id);
            checkTensorField("kernel pages", inputs.kv_cache_kernel_block_id, expected_inputs.kv_cache_kernel_block_id);
        }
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

    // Test stand-in for the shared MTP hidden buffer view (CP-local or DSpARK aux rows).
    void setMtpTargetHiddenStates(torch::Tensor rows) {
        mtp_target_hidden_rows_ = std::move(rows);
    }

    torch::Tensor getMtpTargetHiddenStates(int64_t num_tokens) override {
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
    bool                                       skip_input_check_ = false;
    size_t                                     forward_count_    = 0;
    std::optional<bool>                        expected_is_target_verify_;
    std::optional<std::string>                 deferred_hidden_state_capture_error_;
    std::string                                publication_error_;
    std::exception_ptr                         publication_exception_;
    std::function<void()>                      publication_observer_;
    std::function<void()>                      forward_observer_;
    std::function<void(const GptModelInputs&)> input_observer_;
    std::shared_ptr<std::vector<std::string>>  event_log_;
    std::string                                event_name_;
};

class FakeFastTopKSampler: public spec::FastTopKSampler {
public:
    FakeFastTopKSampler(): spec::FastTopKSampler(torch::Tensor()) {}

    spec::FastTopKSamplerOutput forward(const torch::Tensor& logits, int top_k = 1) override {
        ++forward_count_;
        checkInputs(logits);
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

private:
    TestDataHolder<torch::Tensor>               logits_holder;
    TestDataHolder<spec::FastTopKSamplerOutput> output_holder;
    size_t                                      forward_count_ = 0;
};

class FakeSpeculativeSampler: public spec::SpeculativeSampler {
public:
    FakeSpeculativeSampler(size_t propose_step): spec::SpeculativeSampler(torch::Tensor(), propose_step) {}

    spec::SpeculativeSamplerOutput forward(const std::list<GenerateStreamPtr>& streams,
                                           SamplerOutput&                      draft_sampler_output,
                                           SamplerOutput&                      target_sampler_output) override {
        ++forward_count_;
        return output_holder.get();
    }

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
        // Keep output row restoration when substituting the sampling result.
        checkInputs(inputs);
        auto output = output_holder.get();
        return inputs.row_mapping ? scatterSamplingRows(output, inputs.row_mapping->dense_to_packed) : output;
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
    explicit RejectDraftTokenSpecProcessor(int32_t rejected_token, int64_t accepted_token_len, int max_drafts = -1):
        rejected_token_(rejected_token), accepted_token_len_(accepted_token_len), max_drafts_(max_drafts) {}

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
        return ErrorResult<int>(max_drafts_ < 0 ? int(request.propose_step) :
                                                  std::min(max_drafts_, int(request.propose_step)));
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
    int     max_drafts_;

    mutable std::mutex   observation_mutex_;
    std::thread::id      invocation_thread_id_;
    std::vector<int32_t> observed_draft_tokens_;
};

class DelayedSpecProcessor: public RejectDraftTokenSpecProcessor {
public:
    using RejectDraftTokenSpecProcessor::RejectDraftTokenSpecProcessor;

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        return RejectDraftTokenSpecProcessor::prepareSpeculative(request);
    }
};

struct MtpExecutorComponents {
    std::unique_ptr<MtpExecutor>            executor;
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

class MtpExecutorTest: public DeviceTestBase {
public:
    void              runDSparkSpecLogitsScenario(std::optional<int64_t> bounded_budget);
    void              runMainThreadWaitScenario(int gamma, bool with_processor, bool bookkeeping_already_done = false);
    void              runDSparkPackedCommitScenario(bool adaptive);
    void              runDSparkNgramTwoReorderedRounds(bool gate_bookkeeping);
    void              runPackedDSparkDecodeCases(const std::vector<std::pair<bool, double>>& cases);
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
        if (sp_output_buffer->propose_tokens_gpu.defined()) {
            // Async device state carries the new proposal only in the GPU
            // mirror; the legacy CPU proposal slot intentionally stays stale.
            ASSERT_FALSE(expect_propose_tokens.empty());
            EXPECT_EQ(expect_propose_tokens.front(), tokens_h.reshape({-1})[0].item<int32_t>());
            EXPECT_EQ(vector<int>(expect_propose_tokens.begin() + 1, expect_propose_tokens.end()),
                      toVec<int>(sp_output_buffer->propose_tokens_gpu));
        } else {
            EXPECT_EQ(expect_propose_tokens, toVec<int>(tokens_h));
        }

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

        model_config.max_seq_len                           = test_config.max_seq_len;
        model_config.vocab_size                            = test_config.vocab_size;
        model_config.num_layers                            = test_config.num_layers;
        model_config.mm_model_config.mm_position_ids_style = test_config.mm_position_ids_style;
        model_config.attn_config.rope_config.index_factor  = test_config.position_id_len_factor;
        sp_config.type                                     = test_config.sp_type;
        sp_config.gen_num_per_cycle                        = test_config.gen_num_per_cycle;
        sp_config.sp_dspark_mask_token_id                  = test_config.dspark_mask_token_id;
        if (test_config.dspark_ngram_width) {
            sp_config.sp_dspark_ngram_mode              = "tail_extend";
            sp_config.sp_dspark_verify_max_draft_tokens = test_config.dspark_ngram_width;
        }
        if (test_config.packed_dspark_budget) {
            model_config.model_type                 = "deepseek_v41";
            sp_config.model_type                    = "deepseek_v41_dspark";
            sp_config.sp_dspark_confidence_mode     = "bounded";
            sp_config.sp_dspark_verify_mode         = "packed";
            sp_config.sp_dspark_verify_budget       = *test_config.packed_dspark_budget;
            sp_config.sp_dspark_draft_rows_by_batch = test_config.dspark_draft_rows_by_batch;
        }

        resource_context.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                                            /*block_num=*/10,
                                                                            /*tokens_per_block=*/2,
                                                                            rtp_llm::TYPE_INT8,
                                                                            /*local_head_num_kv=*/128,
                                                                            /*size_per_head=*/256));
        resource_context.role_type = test_config.role_type;

        EngineInitParams params        = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
        params.sp_config               = sp_config;
        if (test_config.dspark_ngram_width) {
            // MockEngine supplies a 20-token context. The ngram fixture emits two full W+1 packets.
            model_config.max_seq_len         = test_config.max_seq_len;
            params.model_config_.max_seq_len = test_config.max_seq_len;
        }
        params.pd_sep_config.role_type = test_config.role_type;
        params.parallelism_config.role_type = test_config.role_type;
        if (!test_config.dspark_draft_rows_by_batch.empty()) {
            const auto batch_limit = static_cast<int>(test_config.dspark_draft_rows_by_batch.size() - 1);
            params.concurrency_config.concurrency_limit   = batch_limit;
            params.runtime_config.max_generate_batch_size = batch_limit;
        }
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

        auto cache_sp_config = sp_config;
        // The fixture owns one draft cache module. DSpARK always uses one module, independently
        // of its neural width, and its cache reservation must see the real N/W configuration.
        if (cache_sp_config.type != SP_TYPE_DSPARK) {
            cache_sp_config.gen_num_per_cycle = 1;
        }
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
            if (test_config.packed_dspark_budget) {
                mtp_params->gpt_weights.dspark_confidence_head =
                    torch::zeros({1, params.model_config_.hidden_size + 1}, markov_options);
            }
        }

        mtp_model_params->push_back(std::move(mtp_params));

        auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
            test_config.sp_type, sp_config.gen_num_per_cycle, std::move(mtp_model_params));

        // Create cache managers
        auto cache_manager = std::make_shared<KVCacheManager>(cache_config);
        cache_manager->init();

        // Create MtpExecutor
        auto executor = std::make_unique<MtpExecutor>(params, propose_params, cache_manager);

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

    void runTargetOnlyPrefillScenario(RoleType                   role_type,
                                      bool                       enable_ffn_disaggregate,
                                      bool                       simulate_multi_dp,
                                      bool                       expect_draft_forward,
                                      bool                       simulate_cp_mutation   = false,
                                      std::optional<std::string> deferred_capture_error = std::nullopt,
                                      SpeculativeType            sp_type                = SP_TYPE_MTP,
                                      bool                       existing_stream_error  = false) {
        MtpExecutorTestConfig test_config;
        test_config.role_type = role_type;
        test_config.sp_type   = sp_type;
        if (sp_type == SP_TYPE_DSPARK) {
            test_config.dspark_mask_token_id = 0;
        }
        auto components                               = createMtpExecutorComponents(test_config);
        components.executor->enable_ffn_disaggregate_ = enable_ffn_disaggregate;
        if (simulate_multi_dp) {
            ASSERT_EQ(components.executor->parallelism_config_.tp_size, 1);
            components.executor->parallelism_config_.dp_size    = 2;
            components.executor->parallelism_config_.world_size = 2;
        }
        if (simulate_cp_mutation) {
            components.executor->parallelism_config_.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
        }

        auto target_only_stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1, 2, 3}, 0);
        target_only_stream->generateConfig()->aux_info = true;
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
        if (simulate_cp_mutation) {
            components.fake_target_model->setPostForwardInputMutation(torch::tensor({0, 1}, torch::kInt32),
                                                                      torch::tensor({2}, torch::kInt32));
            components.fake_target_model->setMtpTargetHiddenStates(target_output.all_hidden_states.narrow(0, 0, 2));
            EXPECT_TRUE(components.fake_target_model->hasMtpTargetHiddenBuffer());
        }

        if (expect_draft_forward) {
            auto draft_input                  = GptModelInputs{};
            draft_input.combo_tokens          = sp_type == SP_TYPE_DSPARK ? torch::tensor({0, 1, 2, 3}, torch::kInt32) :
                                                                            torch::tensor({1, 2, 3, 0}, torch::kInt32);
            draft_input.input_lengths         = torch::tensor({4}, torch::kInt32);
            draft_input.prefix_lengths        = torch::tensor({0}, torch::kInt32);
            draft_input.lm_output_indexes     = torch::tensor({3}, torch::kInt32);
            draft_input.last_hidden_states    = simulate_cp_mutation ? target_output.all_hidden_states.narrow(0, 0, 2) :
                                                                       target_output.all_hidden_states;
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

        auto status = components.executor->process({target_only_stream});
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
            if (role_type == RoleType::PREFILL) {
                const auto& batch = output.value().generate_outputs[0].aux_info.prefill_batch;
                ASSERT_TRUE(batch);
                EXPECT_EQ(batch->batch_size, 1);
                EXPECT_EQ(batch->computeTokens(), 4);
                EXPECT_GT(batch->actual_ms, 0);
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

    void runSingleBatchPrefillScenario(bool simulate_cp_mutation, bool with_cp_hidden_buffers = true);
    void runSingleBatchDecodeScenario(bool with_prefill_only);

    void setupAlignmentModel(FakeModel*          model,
                             vector<string>&     forward_trace,
                             const string&       label,
                             const vector<bool>& target_verify) {
        model->setSkipInputCheck(true);
        model->setExpectedTargetVerify(target_verify);
        model->setForwardTrace(&forward_trace, label);
        model->setOutputs(vector<GptModelOutputs>(target_verify.size()));
    }

    void runEmptyAlignmentScenario(RoleType              role_type,
                                   SpeculativeType       sp_type,
                                   size_t                propose_step,
                                   bool                  is_ffn_rank,
                                   const vector<string>& expected_trace,
                                   const vector<size_t>& expected_counts,
                                   const vector<bool>&   target_verify,
                                   const vector<bool>&   draft_verify,
                                   const vector<bool>&   commit_verify = {},
                                   const string&         commit_label  = "") {
        ASSERT_EQ(expected_counts.size(), 3);
        MtpExecutorTestConfig test_config;
        test_config.role_type         = role_type;
        test_config.gen_num_per_cycle = propose_step;
        test_config.sp_type           = sp_type;
        if (sp_type == SP_TYPE_DSPARK) {
            test_config.dspark_mask_token_id = 0;
        }
        auto components                               = createMtpExecutorComponents(test_config);
        components.executor->enable_ffn_disaggregate_ = true;
        components.executor->parallelism_config_.ffn_disaggregate_config.enable_ffn_disaggregate = true;
        components.executor->parallelism_config_.ffn_disaggregate_config.is_ffn_rank             = is_ffn_rank;

        vector<string> forward_trace;
        auto*          target_model        = components.fake_target_model.get();
        auto*          draft_model         = components.fake_draft_model.get();
        auto*          draft_sampler       = components.fake_fast_topk_sampler.get();
        auto*          speculative_sampler = components.fake_speculative_sampler.get();
        auto*          target_sampler      = components.fake_sampler.get();
        setupAlignmentModel(target_model, forward_trace, "target", target_verify);
        setupAlignmentModel(
            draft_model, forward_trace, sp_type == SP_TYPE_DSPARK ? "dspark_propose" : "draft", draft_verify);

        // Exercise both commit installation paths, including the separately owned SP prefill slot.
        std::shared_ptr<FakeModel> sp_prefill_draft_model;
        FakeModel*                 commit_model = nullptr;
        if (commit_label == "sp_prefill_draft") {
            sp_prefill_draft_model = std::make_shared<FakeModel>();
            commit_model           = sp_prefill_draft_model.get();
        } else if (!commit_verify.empty()) {
            commit_model = components.fake_draft_prefill_model.get();
        }
        if (commit_model) {
            setupAlignmentModel(commit_model, forward_trace, commit_label, commit_verify);
        }
        std::unique_ptr<FakeModel> draft_prefill_model;
        if (commit_model && !sp_prefill_draft_model) {
            draft_prefill_model = std::move(components.fake_draft_prefill_model);
        }
        setupFakeModels(components.executor.get(),
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler),
                        std::move(draft_prefill_model));
        if (sp_prefill_draft_model) {
            components.executor->sp_prefill_draft_model_ = sp_prefill_draft_model;
        }

        ASSERT_TRUE(components.executor->process({}).ok());
        EXPECT_EQ(forward_trace, expected_trace);
        EXPECT_EQ(target_model->forwardCount(), expected_counts[0]);
        EXPECT_EQ(draft_model->forwardCount(), expected_counts[1]);
        EXPECT_FALSE(target_model->hasPendingTargetVerify());
        EXPECT_FALSE(draft_model->hasPendingTargetVerify());
        if (commit_model) {
            EXPECT_EQ(commit_model->forwardCount(), expected_counts[2]);
            EXPECT_FALSE(commit_model->hasPendingTargetVerify());
        }
        EXPECT_EQ(draft_sampler->forwardCount(), 0);
        EXPECT_EQ(speculative_sampler->forwardCount(), 0);
        EXPECT_EQ(target_sampler->forwardCount(), 0);
    }

    GptModelOutputs createRandomGptModelOutputs(size_t token_num, size_t vocab_size, size_t hidden_size) {
        auto output              = GptModelOutputs{};
        output.logits            = torch::rand({(int64_t)token_num, (int64_t)vocab_size}, torch::kFloat32);
        output.all_hidden_states = torch::rand({(int64_t)token_num, (int64_t)hidden_size}, torch::kFloat32);
        return output;
    }
};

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
        EXPECT_TRUE(saw_draft_prepare);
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
    StreamGroups     streams(std::list<GenerateStreamPtr>{});
    DSparkRoundState round;
    SamplerOutput    output;
    int64_t          forward_us = 0;
    executor->runDSparkProposal(input, streams, round, output, forward_us);
    EXPECT_TRUE(saw_proposal);
}

INSTANTIATE_TEST_SUITE_P(CacheTopology, MtpCacheStrideTest, ::testing::Values(0, 1, 2));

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

TEST_F(MtpExecutorTest, testPackedDsparkKeepsSharedIdentityAndCommitOnlyPrefill) {
    py::scoped_interpreter interpreter;
    auto module = py::module_::import("__main__");
    py::class_<torch_ext::PyModelInitResources>(module, "PackedRoleModelInitResources");
    auto py_model = py::module_::import("types").attr("SimpleNamespace")();
    py_model.attr("initialize") = py::cpp_function([](py::object) { return true; });
    auto forward = py::cpp_function([](py::args) { ADD_FAILURE() << "role admission must not run model forward"; });
    py_model.attr("forward") = forward;
    py_model.attr("forward_propose") = forward;
    py_model.attr("forward_commit") = forward;
    py_model.attr("get_eplb_layers") = py::cpp_function([]() { return py::list(); });
    ModelConfig model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.model_config_.model_type = "deepseek_v41";
    params.device_resource_config.enable_layer_micro_batch = 0;
    params.hw_kernel_config.enable_cuda_graph = false;
    params.py_model = py_model;
    params.py_sp_model = py_model;
    params.sp_config.type = SP_TYPE_DSPARK;
    params.sp_config.model_type = "deepseek_v41_dspark";
    params.sp_config.gen_num_per_cycle = 5;
    params.sp_config.sp_dspark_mask_token_id = 0;
    params.sp_config.sp_dspark_confidence_mode = "bounded";
    params.sp_config.sp_dspark_verify_budget = 3;
    params.sp_config.sp_dspark_verify_mode = "packed";
    auto make_propose = [&] {
        auto draft = std::make_unique<EngineInitParams>(params);
        draft->model_id = 1;
        const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        draft->gpt_weights.dspark_markov_w1 = torch::zeros({params.model_config_.vocab_size, 1}, options);
        draft->gpt_weights.dspark_markov_w2 = torch::zeros({params.model_config_.vocab_size, 1}, options);
        draft->gpt_weights.dspark_confidence_head = torch::zeros({1, params.model_config_.hidden_size + 1}, options);
        auto modules = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        modules->push_back(std::move(draft));
        return std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_DSPARK, 5, std::move(modules));
    };
    for (const std::string budget_mode : {"fixed", "adaptive"}) {
        params.sp_config.sp_dspark_verify_budget_mode = budget_mode;
        const auto shared_identity = params.sp_config.to_string();
        for (const auto role : {RoleType::PREFILL, RoleType::DECODE}) {
            SCOPED_TRACE(::testing::Message() << budget_mode << " role=" << static_cast<int>(role));
            params.pd_sep_config.role_type = role;
            params.parallelism_config.role_type = role;
            auto propose = make_propose();
            MtpExecutor executor(params, propose, nullptr);
            const bool prefill = role == RoleType::PREFILL;
            EXPECT_TRUE(executor.is_dspark_);
            EXPECT_EQ(executor.dspark_prefill_commit_only_, prefill);
            EXPECT_EQ(executor.dspark_packed_verify_, !prefill);
            EXPECT_EQ(executor.dspark_adaptive_budget_ != nullptr, !prefill && budget_mode == "adaptive");
            EXPECT_EQ(executor.draft_model_ != nullptr, !prefill);
            EXPECT_NE(executor.sp_prefill_draft_model_, nullptr);
            EXPECT_EQ(params.sp_config.to_string(), shared_identity);
        }
    }
    params.sp_config.sp_dspark_verify_budget_mode = "fixed";
    // Invalid executing roles and missing budgets still fail before wrappers.
    for (int invalid = 0; invalid < 3; ++invalid) {
        params.pd_sep_config.role_type = invalid == 0 ? RoleType::DECODE :
                                              invalid == 1 ? RoleType::PDFUSION : RoleType::PREFILL;
        params.parallelism_config.role_type = params.pd_sep_config.role_type;
        params.parallelism_config.tp_size = invalid == 0 ? 4 : 1;
        params.sp_config.sp_dspark_verify_budget = invalid == 2 ? -1 : 3;
        auto propose = make_propose();
        try {
            MtpExecutor executor(params, propose, nullptr);
            FAIL() << "invalid packed DSpARK role/budget must be rejected";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("Packed DSpARK configuration requires"), std::string::npos);
        }
    }
}

TEST_F(MtpExecutorTest, testRealModelWrappersEnableEplbForDSparkProposals) {
    py::scoped_interpreter interpreter;
    // Format Python errors before interpreter teardown, rather than in gtest.
    try {
    // Match NormalEngineCustomOutputTest's embedded-torch setup: KVCM's
    // OpenSSL symbols conflict with Python's _hashlib in this linked binary.
    py::exec(R"(
import os, sys
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
import torch)");
    c10::InferenceMode inference_guard(true);
    auto               module = py::module_::import("__main__");
    py::class_<torch_ext::PyModelInitResources>(module, "TestModelInitResources");
    py::class_<torch_ext::PyModelInputs>(module, "TestModelInputs");
    py::class_<torch_ext::PyModelOutputs>(module, "TestModelOutputs");
    auto types                         = py::module_::import("types");
    auto py_model                      = types.attr("SimpleNamespace")();
    py_model.attr("initialize")        = py::cpp_function([](py::object) { return true; });
    bool expect_counts                 = false;
    auto forward                       = py::cpp_function([&](const torch_ext::PyModelInputs& inputs, py::object) {
        EXPECT_EQ(inputs.expert_token_counts.defined(), expect_counts);
        if (inputs.expert_token_counts.defined()) {
            inputs.expert_token_counts.add_(1);
        }
        return torch_ext::PyModelOutputs(
            torch::zeros({inputs.input_ids.numel(), 1}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)));
    });
    py_model.attr("prepare_fmha_impl") = py::cpp_function([](py::args) { return py::none(); });
    py_model.attr("forward")           = forward;
    py_model.attr("forward_propose")   = forward;
    py_model.attr("forward_commit")    = forward;
    py_model.attr("get_eplb_layers")   = py::cpp_function([]() { return py::list(); });

    int                runtime_initializations = 0;
    std::array<int, 2> runtime_steps{};
    auto               runtime_module            = types.attr("ModuleType")("rtp_llm.eplb.runtime");
    runtime_module.attr("RuntimeExpertBalancer") = py::cpp_function([&](py::object,
                                                                        py::object config,
                                                                        size_t     ep_rank,
                                                                        size_t     ep_size,
                                                                        size_t     model_id,
                                                                        bool,
                                                                        bool sync_prompt_phase) {
        ++runtime_initializations;
        EXPECT_EQ(config.attr("eplb_mode").cast<int>(), static_cast<int>(EplbMode::ALL));
        EXPECT_EQ(ep_rank, 0);
        EXPECT_EQ(ep_size, 1);
        EXPECT_EQ(model_id, runtime_initializations - 1);
        EXPECT_FALSE(sync_prompt_phase);
        auto runtime         = types.attr("SimpleNamespace")();
        runtime.attr("step") = py::cpp_function([&, model_id](const torch::Tensor& counts, bool is_prompt) {
            EXPECT_FALSE(is_prompt);
            EXPECT_TRUE(counts.eq(1).all().item<bool>());
            ++runtime_steps[model_id];
            return false;
        });
        return runtime;
    });
    py::dict replacements;
    replacements["rtp_llm.eplb.runtime"] = runtime_module;
    auto runtime_patch = py::module_::import("unittest.mock").attr("patch").attr("dict")("sys.modules", replacements);
    runtime_patch.attr("__enter__")();

    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.model_config_.moe_style                         = 1;
    params.model_config_.expert_num                        = 2;
    params.model_config_.moe_k                             = 1;
    params.eplb_config.eplb_metrics_report_interval        = 2;
    params.eplb_config.eplb_stats_window_size              = 1;
    params.device_resource_config.enable_layer_micro_batch = 0;
    params.sp_config.gen_num_per_cycle                     = 1;
    params.sp_config.sp_dspark_mask_token_id               = 0;
    params.py_model                                        = py_model;
    params.py_sp_model                                     = py_model;

    for (auto mode : {EplbMode::NONE, EplbMode::ALL}) {
        params.eplb_config.eplb_mode = mode;
        for (auto sp_type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
            for (auto role : {RoleType::PREFILL, RoleType::DECODE}) {
                for (bool enable_graph : {false, true}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "mode=" << static_cast<int>(mode) << " sp_type=" << static_cast<int>(sp_type)
                                 << " role=" << static_cast<int>(role) << " enable_graph=" << enable_graph);
                    runtime_initializations = 0;
                    runtime_steps           = {};
                    params.metrics_reporter =
                        std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
                    params.sp_config.type                     = sp_type;
                    params.pd_sep_config.role_type            = role;
                    params.parallelism_config.role_type       = role;
                    params.hw_kernel_config.enable_cuda_graph = enable_graph;
                    auto draft_params                         = std::make_unique<EngineInitParams>(params);
                    draft_params->model_id                    = 1;
                    draft_params->eplb_config = sp_type == SP_TYPE_DSPARK ? params.eplb_config : EPLBConfig{};
                    if (sp_type == SP_TYPE_DSPARK) {
                        const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
                        draft_params->gpt_weights.dspark_markov_w1 =
                            torch::zeros({params.model_config_.vocab_size, 1}, options);
                        draft_params->gpt_weights.dspark_markov_w2 =
                            torch::zeros({params.model_config_.vocab_size, 1}, options);
                    }
                    auto draft_models = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
                    draft_models->push_back(std::move(draft_params));
                    auto propose_params = std::make_unique<ProposeModelEngineInitParams>(
                        sp_type, params.sp_config.gen_num_per_cycle, std::move(draft_models));

                    // Real wrapper selection and balancer lifecycle; no cache means no graph capture.
                    // The Python planner alone is scripted, so no checkpoint or migration is needed here.
                    MtpExecutor executor(params, propose_params, nullptr);
                    auto*       target = dynamic_cast<PyWrappedModel*>(executor.model_.get());
                    ASSERT_NE(target, nullptr);
                    const auto& target_counts = target->expert_balancer_.stable_expert_token_counts();
                    ASSERT_TRUE(target_counts.defined());
                    EXPECT_EQ(target_counts.sizes(), (torch::IntArrayRef{2, 2}));
                    const bool draft_eplb        = sp_type == SP_TYPE_DSPARK && role != RoleType::PREFILL;
                    const int  expected_runtimes = mode == EplbMode::ALL ? 1 + draft_eplb : 0;
                    EXPECT_EQ(runtime_initializations, expected_runtimes);
                    EXPECT_EQ(target->expert_balancer_.runtime_requested_, mode == EplbMode::ALL);

                    const bool expect_propose = sp_type != SP_TYPE_DSPARK || role != RoleType::PREFILL;
                    const bool expect_commit  = enable_graph || sp_type == SP_TYPE_DSPARK;
                    EXPECT_EQ(executor.draft_model_ != nullptr, expect_propose);
                    EXPECT_EQ(executor.sp_prefill_draft_model_ != nullptr, expect_commit);
                    for (auto* model : {executor.draft_model_.get(), executor.sp_prefill_draft_model_.get()}) {
                        if (model) {
                            auto* draft = dynamic_cast<PyWrappedModel*>(model);
                            ASSERT_NE(draft, nullptr);
                            const bool  enabled = draft_eplb && model == executor.draft_model_.get();
                            const auto& counts  = draft->expert_balancer_.stable_expert_token_counts();
                            EXPECT_EQ(counts.defined(), enabled);
                            EXPECT_EQ(draft->expert_balancer_.runtime_requested_, enabled && mode == EplbMode::ALL);
                            EXPECT_EQ(draft->expert_balancer_.load_monitor_ != nullptr, enabled);
                            if (enabled) {
                                EXPECT_EQ(counts.sizes(), (torch::IntArrayRef{2, 2}));
                                EXPECT_NE(counts.data_ptr(), target_counts.data_ptr());
                                EXPECT_EQ(draft->expert_balancer_.config_.to_string(), params.eplb_config.to_string());
                            } else {
                                draft->expert_balancer_.step(true);
                                draft->expert_balancer_.step();
                            }
                        }
                    }
                    EXPECT_EQ(runtime_initializations, expected_runtimes);
                    if (sp_type == SP_TYPE_DSPARK && role == RoleType::DECODE) {
                        GptModelInputs inputs;
                        const auto     options  = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
                        inputs.combo_tokens     = torch::zeros({1}, options);
                        inputs.input_lengths    = torch::ones({1}, options);
                        inputs.prefix_lengths   = torch::zeros({1}, options);
                        inputs.sequence_lengths = torch::empty({0}, options);
                        inputs.is_target_verify = true;
                        inputs.skip_lm_head     = true;
                        // Exercise MtpExecutor's real proposal/commit routes and
                        // PyWrappedModel::forward. Only model math/planning is scripted.
                        expect_counts = true;
                        inputs.warmup = true;
                        executor.runDSparkProposeForward(inputs);
                        EXPECT_EQ(runtime_steps[1], 0);
                        inputs.warmup = false;
                        for (int round = 1; round <= 2; ++round) {
                            executor.runDSparkProposeForward(inputs);
                            EXPECT_EQ(runtime_steps[1], mode == EplbMode::ALL ? round : 0);
                            expect_counts = false;
                            executor.runDraftPrefillForward(inputs);
                            EXPECT_EQ(runtime_steps[1], mode == EplbMode::ALL ? round : 0);
                            expect_counts = true;
                        }
                        target->forward(inputs);
                        EXPECT_EQ(runtime_steps[0], mode == EplbMode::ALL ? 1 : 0);
                        auto* metrics = params.metrics_reporter->getMetricsGroup<RtpLLmEplbMetrics>();
                        for (size_t model_id : {0, 1}) {
                            kmonitor::MetricsTags tags("model_id", std::to_string(model_id));
                            tags.AddTag("model_type", model_id == 0 ? "target" : "draft");
                            tags.AddTag("is_serving", "true");
                            auto*                   metric = metrics->step_latency_us_metric->DeclareMetric(&tags);
                            kmonitor::MetricsRecord record(nullptr, nullptr, 0);
                            metric->Snapshot(&record, 1000);
                            EXPECT_EQ(!record.Values().empty(), mode == EplbMode::ALL);
                            metrics->step_latency_us_metric->UndeclareMetric(metric);
                        }
                        auto*                   untagged = metrics->step_latency_us_metric->DeclareMetric(nullptr);
                        kmonitor::MetricsRecord record(nullptr, nullptr, 0);
                        untagged->Snapshot(&record, 1000);
                        EXPECT_TRUE(record.Values().empty());
                        metrics->step_latency_us_metric->UndeclareMetric(untagged);
                    }
                }
            }
        }
    }
    runtime_patch.attr("__exit__")(py::none(), py::none(), py::none());
    } catch (const py::error_already_set& error) {
        FAIL() << "Embedded Python failure while interpreter is alive: " << error.what();
    }
}

void MtpExecutorTest::runSingleBatchPrefillScenario(bool simulate_cp_mutation, bool with_cp_hidden_buffers) {
    MtpExecutorTestConfig test_config;
    test_config.gen_num_per_cycle = 4;
    auto components               = createMtpExecutorComponents(test_config);
    if (simulate_cp_mutation) {
        components.executor->parallelism_config_.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    }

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
            (void)components.executor->process({stream1});
            FAIL() << "expected CP prefill to reject a missing draft last-hidden buffer";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("CP MTP draft last-hidden buffer must contain per-request rows"),
                      std::string::npos);
        }
        return;
    }

    // Verify executor was created successfully
    auto status = components.executor->process({stream1});
    ASSERT_TRUE(status.ok());
    if (simulate_cp_mutation) {
        EXPECT_FALSE(stream1->hasError());
    }

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {0.17, 0.18});
    if (simulate_cp_mutation) {
        EXPECT_EQ(target_model->forwardCount(), 1);
        EXPECT_EQ(draft_model->forwardCount(), 1);
        EXPECT_EQ(draft_sampler->forwardCount(), 1);
        EXPECT_EQ(speculative_sampler->forwardCount(), 0);
        EXPECT_EQ(target_sampler->forwardCount(), 1);
    }
}

TEST_F(MtpExecutorTest, testSingleBatchPrefill) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/false);
}

TEST_F(MtpExecutorTest, testSingleBatchPrefillRestoresCpInputBeforeDraftShift) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/true);
}

TEST_F(MtpExecutorTest, testCpPrefillDoesNotFallBackWithoutHiddenBuffers) {
    runSingleBatchPrefillScenario(/*simulate_cp_mutation=*/true, /*with_cp_hidden_buffers=*/false);
}

TEST_F(MtpExecutorTest, testTargetOnlyRunsTargetPrefillWithoutDraftOrSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false, false);
}

TEST_F(MtpExecutorTest, testTargetOnlyRunsDraftPrefillForFfnAlignmentWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, false, true);
}

TEST_F(MtpExecutorTest, testTargetOnlyRunsDraftPrefillForMultiDpAlignmentWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, true, true);
}

TEST_F(MtpExecutorTest, testDeferredCaptureErrorCompletesFfnDraftAlignmentBeforeFailing) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, false, true, false, "injected capture failure");
}

TEST_F(MtpExecutorTest, testDeferredCaptureErrorDoesNotOverwriteExistingStreamError) {
    runTargetOnlyPrefillScenario(
        RoleType::PREFILL, false, false, false, false, "injected capture failure", SP_TYPE_MTP, true);
}

TEST_F(MtpExecutorTest, testDeferredCaptureErrorCompletesMultiDpDraftAlignmentBeforeFailing) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, true, true, false, "injected capture failure");
}

TEST_F(MtpExecutorTest, testTargetOnlyRestoresCpInputBeforeDummyDraftShift) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, false, true, true);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlySingleDpRunsCommitBeforeDispatch) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, false, true, false, std::nullopt, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkDeferredCaptureErrorSingleDpRunsCommitBeforeFailing) {
    runTargetOnlyPrefillScenario(
        RoleType::PREFILL, false, false, true, false, "injected dspark capture failure", SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlyFfnAlignmentRunsCommitDraftAfterTargetWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, false, true, false, std::nullopt, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlyMultiDpAlignmentRunsCommitDraftAfterTargetWithoutSampling) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, false, true, true, false, std::nullopt, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkTargetOnlyRestoresCpInputBeforeCommitAlignment) {
    runTargetOnlyPrefillScenario(RoleType::PREFILL, true, false, true, true, std::nullopt, SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkDeferredCaptureErrorCompletesFfnCommitAlignmentBeforeFailing) {
    runTargetOnlyPrefillScenario(
        RoleType::PREFILL, true, false, true, false, "injected dspark capture failure", SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testDSparkDeferredCaptureErrorCompletesMultiDpCommitAlignmentBeforeFailing) {
    runTargetOnlyPrefillScenario(
        RoleType::PREFILL, false, true, true, false, "injected dspark capture failure", SP_TYPE_DSPARK);
}

TEST_F(MtpExecutorTest, testEmptyFfnPrefillRunsAlignmentForwardsWithoutSampling) {
    runEmptyAlignmentScenario(
        RoleType::PREFILL, SP_TYPE_MTP, 4, true, {"target", "draft"}, {1, 1, 0}, {false}, {false});
}

TEST_F(MtpExecutorTest, testEmptyFfnDecodeRunsAlignmentOrderAndUsesSpPrefillDraft) {
    runEmptyAlignmentScenario(RoleType::DECODE,
                              SP_TYPE_MTP,
                              4,
                              true,
                              {"draft", "draft", "draft", "target", "sp_prefill_draft"},
                              {1, 3, 1},
                              {true},
                              {false, false, false},
                              {false},
                              "sp_prefill_draft");
}

TEST_F(MtpExecutorTest, testEmptyFfnDecodeOneStepRunsTargetThenCommitWithoutDraftProposal) {
    runEmptyAlignmentScenario(
        RoleType::DECODE, SP_TYPE_MTP, 1, true, {"target", "commit"}, {1, 0, 1}, {true}, {}, {false}, "commit");
}

TEST_F(MtpExecutorTest, testDSparkEmptyFfnDecodeOneStepRunsProposeTargetCommitAlignment) {
    runEmptyAlignmentScenario(RoleType::DECODE,
                              SP_TYPE_DSPARK,
                              1,
                              true,
                              {"dspark_propose", "target", "dspark_commit"},
                              {1, 1, 1},
                              {true},
                              {true},
                              {true},
                              "dspark_commit");
}

TEST_F(MtpExecutorTest, testDSparkEmptyFfnDecodeMultiStepStillRunsOneProposeTargetCommitAlignment) {
    runEmptyAlignmentScenario(RoleType::DECODE,
                              SP_TYPE_DSPARK,
                              4,
                              true,
                              {"dspark_propose", "target", "dspark_commit"},
                              {1, 1, 1},
                              {true},
                              {true},
                              {true},
                              "dspark_commit");
}

TEST_F(MtpExecutorTest, testDecodeAlignmentRequiresCacheManager) {
    MtpExecutorTestConfig test_config;
    auto                  components = createMtpExecutorComponents(test_config);
    components.executor->cache_manager_.reset();

    GptModelInputs model_input;
    try {
        const auto status = components.executor->runDecodeAlignmentOnly(model_input);
        FAIL() << "expected decode alignment to reject a null cache manager, got: " << status.ToString();
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("decode alignment requires cache manager"), std::string::npos);
    }
}

TEST_F(MtpExecutorTest, testEmptyPdfusionAttentionRunsPrefillAndDecodeAlignmentWithoutSampling) {
    runEmptyAlignmentScenario(RoleType::PDFUSION,
                              SP_TYPE_MTP,
                              4,
                              false,
                              {"target", "draft", "draft", "draft", "draft", "target", "draft"},
                              {2, 5, 0},
                              {false, true},
                              {false, false, false, false, false});
}

TEST_F(MtpExecutorTest, testTargetOnlyEarlyReturnRequiresSingleDpReplicaWithoutFfn) {
    EXPECT_TRUE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(1, false));
    EXPECT_FALSE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(2, false));
    EXPECT_FALSE(MtpExecutor::canEarlyReturnTargetOnlyPrefill(1, true));
}

TEST_F(MtpExecutorTest, testAlignmentOnlyDecodeSyncsOnceAcrossAllRanks) {
    // The alignment-only branch is the single collective site for an empty
    // FFN-disaggregate decode. Rank 0 must not also use the rank-0 pre-sync.
    const std::vector<std::pair<bool, bool>> cases = {
        {true, false},  // alignment-only: sync only in the shared branch
        {false, true},  // normal decode: retain the rank-0 pre-sync
    };
    for (const auto& [alignment_only, should_sync_on_rank0] : cases) {
        EXPECT_EQ(MtpExecutor::shouldSyncDecodeInputOnRank0(alignment_only), should_sync_on_rank0)
            << "alignment_only=" << alignment_only;
    }
}

TEST_F(MtpExecutorTest, testPdfusionEmptyDecodeDoesNotSkipFfnAlignment) {
    EXPECT_TRUE(MtpExecutor::shouldSkipEmptyDecode(true, false));
    EXPECT_FALSE(MtpExecutor::shouldSkipEmptyDecode(true, true));
    EXPECT_FALSE(MtpExecutor::shouldSkipEmptyDecode(false, false));
    EXPECT_FALSE(MtpExecutor::shouldSkipEmptyDecode(false, true));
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
    metrics_collector.executor_collector.model_forward_us = 123;
    components.executor->collectPrefillMetrics(stream_groups, metrics_collector, /*schedule_time_us=*/1);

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
}

TEST_F(MtpExecutorTest, testDecodeRoleRejectsPrefillOnlyWithoutModelWorkWhenFfnDisabled) {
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

    auto status = components.executor->process({stream});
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

    auto status = components.executor->process({stream});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ((std::vector<std::string>{
                  "target.forward", "draft.forward", "target.wait_publication", "draft.wait_publication"}),
              *publication_events);
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3, 1}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    EXPECT_TRUE(stream->getProposeToken().empty());
}

TEST_F(MtpExecutorTest, testDSparkPublicationFailurePreventsPrefillDispatch) {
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
    components.fake_target_model->setPublicationException(
        std::make_exception_ptr(std::runtime_error("target store wait failed")));

    bool draft_waited = false;
    components.fake_draft_prefill_model->setPublicationObserver([&draft_waited]() { draft_waited = true; });
    components.fake_draft_prefill_model->setPublicationResult("draft store failed");
    size_t reduction_count                                           = 0;
    components.executor->dspark_cache_store_status_reducer_for_test_ = [&reduction_count](bool local_ok) {
        ++reduction_count;
        EXPECT_FALSE(local_ok);
        return local_ok;
    };

    GptModelInputs commit_input     = target_input;
    commit_input.last_hidden_states = target_output.all_hidden_states;
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({GptModelOutputs{}});
    components.fake_draft_prefill_model->expectTargetVerify(false);

    auto sampler_input  = SamplerInputs{target_output.logits};
    auto sampler_output = SamplerOutput{torch::tensor({1}, torch::kInt32).reshape({1, 1})};
    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({sampler_output});

    auto* draft_prefill = components.fake_draft_prefill_model.get();
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    auto status = components.executor->process({stream});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(draft_prefill->forwardCount(), 1u);
    EXPECT_TRUE(draft_waited);
    EXPECT_EQ(reduction_count, 1u);
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
}

TEST_F(MtpExecutorTest, testDSparkRemoteTpRankFailurePreventsPrefillDispatch) {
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

    bool   observed_local_ok                                         = false;
    size_t reduction_count                                           = 0;
    components.executor->dspark_cache_store_status_reducer_for_test_ = [&observed_local_ok,
                                                                        &reduction_count](bool local_ok) {
        observed_local_ok = local_ok;
        ++reduction_count;
        return false;  // Simulate one different TP rank publishing a failure.
    };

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

    auto status = components.executor->process({stream});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_TRUE(observed_local_ok);
    EXPECT_EQ(reduction_count, 1u);
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ((std::vector<int>{0, 1, 2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
}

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
    auto status = components.executor->process({stream1, stream2});
    ASSERT_TRUE(status.ok());

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {0.17, 0.18});
    checkOutput(stream2, {2, 3, 0}, {0, 1}, {0.0, 0.0, 1.0, 0.0}, {1.13, 1.14});
}

void MtpExecutorTest::runSingleBatchDecodeScenario(bool with_prefill_only) {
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
    auto components                 = createMtpExecutorComponents(test_config);

    size_t batch_size = 1;

    auto stream1_new_tokens        = torch::tensor({{2}}, torch::kInt32);
    auto stream1_hidden_states     = torch::tensor({{0.03f, 0.04f}});
    auto stream1_draft_token_probs = torch::tensor({{0.0f, 0.0f, 1.0f, 0.0f}});

    StreamSpecUpdateInfo spec_update_info1{stream1_new_tokens, 1, 3, stream1_hidden_states, stream1_draft_token_probs};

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

    next_draft_input.last_hidden_states = target_output.all_hidden_states.narrow(0, 0, 3);

    if (components.executor->useStreamAsync()) {
        // Async MTP device state keeps the full verify width; only the
        // accepted prefix is committed to the stream after the worker joins.
        next_draft_input.combo_tokens       = torch::tensor({3, 2, 0, 0, 0}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({5}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states = next_draft_output.all_hidden_states.to(torch::kCUDA);
    }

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
                                   .reshape({(int64_t)(batch_size * (propose_step + 1)), (int64_t)vocab_size});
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

    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }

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

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    // Verify executor was created successfully
    auto status = with_prefill_only ? components.executor->process({prefill_only_stream, stream1}) :
                                      components.executor->process({stream1});
    ASSERT_TRUE(status.ok());
    stream1->waitPendingAsyncBookkeeping();
    if (components.executor->useStreamAsync()) {
        const auto state = stream1->getMtpAsyncDeviceState();
        EXPECT_GT(state.epoch, 0u);
        EXPECT_EQ(state.next_seq_len_upper_bound, 8);
        ASSERT_TRUE(state.next_seq_len_gpu.defined() && state.next_seq_len_gpu.is_cuda());
        EXPECT_EQ(state.next_seq_len_gpu.cpu().item<int32_t>(), 6);
        EXPECT_EQ(stream1->seqLength(), 6);
    }
    if (with_prefill_only) {
        EXPECT_TRUE(prefill_only_stream->hasEvent(StreamEvents::GenerateDone));
        auto prefill_output = prefill_only_stream->nextOutput();
        ASSERT_TRUE(prefill_output.ok());
        ASSERT_EQ(prefill_output.value().generate_outputs.size(), 1);
        EXPECT_TRUE(prefill_output.value().generate_outputs[0].finished);
        EXPECT_EQ(prefill_output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
    }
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
    StreamSpecUpdateInfo spec_update_info{stream_new_tokens, 1, 3, stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->logits_processor_list_.push_back(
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

    if (components.executor->useStreamAsync()) {
        // Async MTP keeps the full verify width before committing the accepted prefix.
        next_draft_input.combo_tokens       = torch::tensor({1, 0, 0}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({3}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states =
            torch::tensor({0.21f, 0.22f, 0.0f, 0.0f, 0.0f, 0.0f}).reshape({3, 2}).to(torch::kCUDA);
    }

    components.fake_draft_model->setInputs({draft_input_1, next_draft_input});
    components.fake_draft_model->setOutputs({draft_output_1, next_draft_output});
    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});

    auto draft_sampler_output_1 = spec::FastTopKSamplerOutput{torch::tensor({1.0f, 0.0f, 0.0f, 0.0f}).reshape({1, 4}),
                                                              torch::tensor({0}, torch::kInt32).reshape({1, 1})};
    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }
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
    speculative_sampler_output.accept_len_cpu    = torch::tensor({1}, torch::kInt32);
    speculative_sampler_output.accept_len        = speculative_sampler_output.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({speculative_sampler_output});

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    auto status = components.executor->process({stream});
    ASSERT_TRUE(status.ok());
    stream->waitPendingAsyncBookkeeping();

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

void MtpExecutorTest::runMainThreadWaitScenario(int gamma, bool with_processor, bool bookkeeping_already_done) {
    MtpExecutorTestConfig config;
    config.vocab_size = config.vocab_size_override = 4;
    config.gen_num_per_cycle                       = gamma;
    config.sp_type                                 = SP_TYPE_DSPARK;
    config.dspark_mask_token_id                    = 0;
    auto  components                               = createMtpExecutorComponents(config);
    auto& executor                                 = *components.executor;
    auto  stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample   = false;
    stream->generateConfig()->temperature = 0;
    auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buffer->propose_step               = gamma;
    sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
    stream->setSPOutputBuffer(sp_buffer);
    stream->specUpdate({torch::tensor({{2}}, torch::kInt32), 1, -1, {}, {}});
    if (with_processor) {
        stream->logits_processor_list_.push_back(std::make_shared<DelayedSpecProcessor>(3, stream->outputTokenLen()));
    }

    const auto      f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto      i32 = f32.dtype(torch::kInt32);
    GptModelOutputs target_output;
    target_output.logits            = torch::ones({gamma + 1, 4}, f32);
    target_output.all_hidden_states = torch::zeros({gamma + 1, 2}, f32);
    components.fake_target_model->setMtpTargetHiddenStates(target_output.all_hidden_states);
    components.fake_target_model->setSkipInputCheck(true);
    components.fake_target_model->setOutputs({target_output});
    GptModelOutputs proposal_output;
    proposal_output.logits = torch::zeros({gamma, 4}, f32);
    proposal_output.logits.select(1, 2).fill_(1);
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->setOutputs({proposal_output});
    GptModelOutputs commit_output;
    commit_output.hidden_states = torch::zeros({gamma + 1, 2}, f32);
    components.fake_draft_prefill_model->setSkipInputCheck(true);
    components.fake_draft_prefill_model->setOutputs({commit_output});

    auto expected_logits = target_output.logits.clone();
    if (with_processor) {
        expected_logits[0][3] = BaseLogitsProcessor::neg_inf;
    }
    components.fake_sampler->setInputs({SamplerInputs{expected_logits}});
    SamplerOutput sample_output{torch::ones({gamma + 1, 1}, i32)};
    sample_output.all_probs = torch::full({gamma + 1, 4}, 0.25, f32);
    components.fake_sampler->setOutputs({sample_output});
    speculative::SpeculativeSamplerOutput accepted;
    accepted.accept_tokens_cpu = torch::ones({1, gamma + 1}, torch::kInt32);
    accepted.accept_tokens     = accepted.accept_tokens_cpu.to(torch::kCUDA);
    accepted.accept_len_cpu    = torch::tensor({1}, torch::kInt32);
    accepted.accept_len        = accepted.accept_len_cpu.to(torch::kCUDA);
    components.fake_speculative_sampler->setOutputs({accepted});

    auto bookkeeping_done = std::make_shared<std::atomic<bool>>(false);
    // Inject after round-head preparation, so only the pre-sampling join can
    // consume this task. Completed tasks must not report their full duration.
    components.fake_target_model->setForwardObserver([&] {
        if (executor.useStreamAsync() && executor.useDropBroadSync()) {
            executor.spec_bookkeeping_runner_.launch([bookkeeping_done] {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                *bookkeeping_done = true;
            });
            if (bookkeeping_already_done) {
                executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
            }
        }
    });
    setupFakeModels(&executor,
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));
    std::list<GenerateStreamPtr> prefill_streams, decode_streams;
    executor.prepareStreams({stream}, prefill_streams, decode_streams);
    ASSERT_TRUE(prefill_streams.empty());
    ASSERT_EQ(decode_streams.size(), 1);
    ASSERT_EQ(stream->scoreLen(), gamma + 1);
    MtpMetricsCollector metrics;
    const auto          status = executor.decodeStep(decode_streams, metrics);
    ASSERT_TRUE(status.ok()) << status.ToString();
    if (executor.useStreamAsync()) {
        executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    }
    EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0), (std::vector<int>{0, 1, 2, 1}));
    const auto& waits = metrics.sp_engine_collector;
    if (!executor.useStreamAsync()) {
        EXPECT_EQ(waits.main_thread_wait_bookkeeping_us, -1);
        EXPECT_EQ(waits.main_thread_wait_spec_verify_us, -1);
        return;
    }
    if (!executor.useDropBroadSync()) {
        EXPECT_EQ(waits.main_thread_wait_bookkeeping_us, 0);
    } else {
        EXPECT_TRUE(bookkeeping_done->load());
        if (bookkeeping_already_done) {
            EXPECT_LT(waits.main_thread_wait_bookkeeping_us, 100000);
        } else {
            EXPECT_GE(waits.main_thread_wait_bookkeeping_us, 100000);
        }
    }
    if (with_processor && gamma > 1) {
        EXPECT_GE(waits.main_thread_wait_spec_verify_us, 100000);
    } else {
        // Inline prepareSpeculative may take 200 ms, but is not an async wait.
        EXPECT_EQ(waits.main_thread_wait_spec_verify_us, 0);
    }
}

TEST_F(MtpExecutorTest, testMainThreadWaitBeforeAsyncVerify) {
    runMainThreadWaitScenario(3, true);
}

TEST_F(MtpExecutorTest, testMainThreadWaitBeforeInlineVerify) {
    runMainThreadWaitScenario(1, true);
}

TEST_F(MtpExecutorTest, testMainThreadWaitBeforeSamplerWithoutProcessor) {
    runMainThreadWaitScenario(3, false);
}

TEST_F(MtpExecutorTest, testMainThreadWaitExcludesCompletedBookkeepingTask) {
    runMainThreadWaitScenario(3, true, true);
}

TEST_F(MtpExecutorTest, testMainThreadWaitSkipsEmptyDecode) {
    auto                components = createMtpExecutorComponents(MtpExecutorTestConfig{});
    MtpMetricsCollector metrics;
    ASSERT_TRUE(components.executor->decodeStep({}, metrics).ok());
    EXPECT_EQ(metrics.sp_engine_collector.main_thread_wait_bookkeeping_us, -1);
    EXPECT_EQ(metrics.sp_engine_collector.main_thread_wait_spec_verify_us, -1);
}

void MtpExecutorTest::runDSparkSpecLogitsScenario(std::optional<int64_t> bounded_budget) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;

    auto components = createMtpExecutorComponents(test_config);
    if (bounded_budget) {
        components.executor->dspark_confidence_mode_ = "bounded";
        components.executor->dspark_verify_budget_   = *bounded_budget;
        components.executor->dspark_confidence_head_ =
            torch::zeros({1, 2}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    }

    GenerateStreamPtr stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample       = false;
    stream->generateConfig()->force_sp_accept = bounded_budget.has_value();
    stream->generateConfig()->temperature     = 0.0f;
    auto sp_buffer                            = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buffer->propose_step                   = gamma;
    sp_buffer->tokens                         = torch::empty({1, 1}, torch::kInt32);
    stream->setSPOutputBuffer(sp_buffer);

    // Simulate the commit-only prefill handoff: append the first target token
    // but leave proposal/probability/hidden state empty. The first decode
    // round must produce its proposal at the round head.
    StreamSpecUpdateInfo spec_update_info{torch::tensor({{2}}, torch::kInt32), 1, -1, {}, {}};
    stream->specUpdate(spec_update_info);
    EXPECT_TRUE(stream->getProposeToken().empty());
    EXPECT_FALSE(stream->getProposeTokensGpu().defined());

    auto processor =
        std::make_shared<RejectDraftTokenSpecProcessor>(3, stream->outputTokenLen(), bounded_budget ? 1 : -1);
    stream->logits_processor_list_.push_back(processor);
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

    // Commit call: dense verify rows at the old prefix (accept-independent).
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
    if (bounded_budget) {
        draft_output.dspark_confidence_hidden_logits = torch::zeros({gamma, 1}, draft_output.logits.options());
    }
    components.fake_draft_model->setInputs({draft_input});
    components.fake_draft_model->setOutputs({draft_output});
    components.fake_draft_model->expectTargetVerify(true);
    components.fake_draft_prefill_model->setInputs({commit_input});
    components.fake_draft_prefill_model->setOutputs({commit_output});
    components.fake_draft_prefill_model->expectTargetVerify(true);

    components.fake_sampler->setInputs({sampler_input});
    components.fake_sampler->setOutputs({target_sampler_output});

    if (bounded_budget) {
        // The second process call must build all three model inputs from the
        // first round's committed stream state, not from the physical gamma.
        const int32_t accepted_count = *bounded_budget == 0 ? 1 : 2;
        const int32_t next_prefix    = 2 + accepted_count;
        const int32_t next_anchor    = *bounded_budget == 0 ? 1 : 2;

        auto second_draft_input           = draft_input;
        second_draft_input.combo_tokens   = torch::tensor({next_anchor, 0, 0}, torch::kInt32);
        second_draft_input.prefix_lengths = torch::tensor({next_prefix}, torch::kInt32);
        components.fake_draft_model->setInputs({second_draft_input});
        components.fake_draft_model->setOutputs({draft_output});
        components.fake_draft_model->expectTargetVerify(true);

        auto second_target_input           = target_input;
        second_target_input.combo_tokens   = torch::tensor({next_anchor, 2, 1, 3}, torch::kInt32);
        second_target_input.prefix_lengths = torch::tensor({next_prefix}, torch::kInt32);
        auto second_target_output          = target_output;
        second_target_output.logits        = target_output.logits.clone();
        components.fake_target_model->setInputs({second_target_input});
        components.fake_target_model->setOutputs({second_target_output});

        auto second_commit_input           = commit_input;
        second_commit_input.combo_tokens   = second_target_input.combo_tokens;
        second_commit_input.prefix_lengths = second_target_input.prefix_lengths;
        components.fake_draft_prefill_model->setInputs({second_commit_input});
        components.fake_draft_prefill_model->setOutputs({commit_output});
        components.fake_draft_prefill_model->expectTargetVerify(true);

        auto second_sampler_input         = SamplerInputs{second_target_output.logits.clone()};
        second_sampler_input.logits[0][3] = BaseLogitsProcessor::neg_inf;
        components.fake_sampler->setInputs({second_sampler_input});
        components.fake_sampler->setOutputs({target_sampler_output});
    }
    auto* target_model = components.fake_target_model.get();
    auto* draft_model  = components.fake_draft_model.get();
    auto* commit_model = components.fake_draft_prefill_model.get();
    auto* sampler      = components.fake_sampler.get();

    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));

    if (bounded_budget) {
        components.executor->setSpeculativeSampler(std::make_unique<spec::SpeculativeSampler>(torch::Tensor(), gamma));
    }
    const size_t     rounds = bounded_budget ? 2 : 1;
    std::vector<int> expected{0, 1, 2};
    for (size_t round = 0; round < rounds; ++round) {
        SCOPED_TRACE(round);
        auto status = components.executor->process({stream});
        ASSERT_TRUE(status.ok()) << status.ToString();
        EXPECT_NE(std::thread::id(), processor->invocationThreadId());
        EXPECT_NE(main_thread_id, processor->invocationThreadId());
        EXPECT_EQ((std::vector<int32_t>{2, 1, 3}), processor->observedDraftTokens());
        if (bounded_budget) {
            ASSERT_FALSE(components.executor->pending_accept_len_metrics_.empty());
            const auto& pending_metrics = components.executor->pending_accept_len_metrics_.back();
            EXPECT_EQ(pending_metrics.total_stream_num, 1);
            EXPECT_EQ(pending_metrics.total_propose_token_num, gamma);
            EXPECT_EQ(pending_metrics.total_verify_draft_token_num, *bounded_budget);
            if (*bounded_budget == 0) {
                expected.push_back(1);
            } else {
                expected.insert(expected.end(), {2, 2});
            }
            EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0), expected);
            EXPECT_EQ(processor->acceptedTokenLen(), stream->outputTokenLen());
            // Check metric cap ownership and forced-accept labels separately
            // at the explicit collection boundary in
            // testDSparkConfidenceMetricsOwnGrammarCapAcrossRounds.
        } else {
            // No reporter is installed: off mode does not queue metrics.
            EXPECT_TRUE(components.executor->pending_accept_len_metrics_.empty());
        }
    }
    EXPECT_EQ(target_model->forwardCount(), rounds);
    EXPECT_EQ(draft_model->forwardCount(), rounds);
    EXPECT_EQ(commit_model->forwardCount(), rounds);
    EXPECT_EQ(sampler->forwardCount(), rounds);
}

void MtpExecutorTest::runDSparkPackedCommitScenario(bool adaptive) {
    constexpr int64_t     batch = 2, gamma = 3, vocab = 4, packed_rows = 4, aux_width = 6;
    MtpExecutorTestConfig config;
    config.vocab_size                = vocab;
    config.vocab_size_override       = vocab;
    config.sp_type                   = SP_TYPE_DSPARK;
    config.dspark_mask_token_id      = 0;
    config.gen_num_per_cycle         = gamma;
    config.role_type                 = RoleType::DECODE;
    auto       components            = createMtpExecutorComponents(config);
    auto&      executor              = *components.executor;
    const auto f32                   = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto i32                   = f32.dtype(torch::kInt32);
    executor.dspark_confidence_mode_ = "bounded";
    executor.dspark_verify_budget_   = adaptive ? 2 : 1;
    executor.dspark_confidence_head_ = torch::zeros({1, 2}, f32);
    executor.dspark_packed_verify_   = true;
    if (adaptive) {
        executor.dspark_adaptive_budget_ = std::make_unique<spec::DSparkAdaptiveBudget>(gamma, 2);
        for (int budget = 0; budget <= gamma; ++budget) {
            for (int sample = 0; sample < 5; ++sample) {
                executor.dspark_adaptive_budget_->observeCost(batch, budget, budget == 1 ? 1.0 : 1000.0);
            }
        }
    }

    std::list<GenerateStreamPtr> streams;
    for (int64_t request = 0; request < batch; ++request) {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        stream->generateInput()->request_id   = request + 1;
        stream->generateConfig()->do_sample   = false;
        stream->generateConfig()->temperature = 0.0f;
        auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buffer->propose_step               = gamma;
        sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
        stream->setSPOutputBuffer(sp_buffer);
        stream->specUpdate({torch::tensor({{2}}, torch::kInt32), 1, -1, {}, {}});
        stream->generateConfig()->return_logprobs = true;
        stream->generateConfig()->top_logprobs    = 2;
        streams.push_back(std::move(stream));
    }

    // The legacy getter deliberately never advances, as happens to Python-side
    // mutable state during graph replay. Normalized output is a different width
    // and poison value. Only the explicit auxiliary output is valid for commit.
    const auto stale_hidden = torch::full({batch * (gamma + 1), aux_width}, -300.f, f32);
    components.fake_target_model->setMtpTargetHiddenStates(stale_hidden);
    const std::array<std::vector<int32_t>, 2>       target_tokens  = {{{2, 1, 1, 2}, {3, 3, 1, 1}}};
    const std::array<std::vector<int32_t>, 2>       target_lengths = {{{3, 1}, {1, 3}}};
    const std::array<std::vector<int32_t>, 2>       prefixes       = {{{2, 2}, {5, 3}}};
    const std::array<std::vector<int64_t>, 2>       dense_rows     = {{{0, 1, 2, 4}, {0, 4, 5, 6}}};
    const std::array<std::vector<int64_t>, 2>       row_requests   = {{{0, 0, 0, 1}, {0, 1, 1, 1}}};
    const std::array<std::vector<int64_t>, 2>       row_positions  = {{{2, 3, 4, 2}, {5, 3, 4, 5}}};
    std::vector<torch::Tensor>                      expected_aux;
    std::array<std::array<torch::Tensor, batch>, 2> expected_token_logprobs;
    std::array<std::array<torch::Tensor, batch>, 2> expected_top_logprob_ids;
    std::array<std::array<torch::Tensor, batch>, 2> expected_top_logprobs;
    for (size_t round = 0; round < 2; ++round) {
        GptModelInputs proposal_input;
        proposal_input.combo_tokens = torch::tensor(
            round == 0 ? std::vector<int32_t>{2, 0, 0, 2, 0, 0} : std::vector<int32_t>{3, 0, 0, 3, 0, 0}, i32);
        proposal_input.input_lengths     = torch::full({batch}, gamma, i32);
        proposal_input.prefix_lengths    = torch::tensor(prefixes[round], i32);
        proposal_input.lm_output_indexes = torch::arange(batch * gamma, i32);
        GptModelOutputs proposal_output;
        proposal_output.logits = torch::tensor({0.f, 10.f, 0.f, 0.f}, f32).repeat({batch * gamma, 1});
        proposal_output.dspark_confidence_hidden_logits =
            torch::tensor(round == 0 ? std::vector<float>{60.f, 60.f, 60.f, -60.f, -60.f, -60.f} :
                                       std::vector<float>{-60.f, -60.f, -60.f, 60.f, 60.f, 60.f},
                          f32)
                .reshape({batch * gamma, 1});
        components.fake_draft_model->setInputs({proposal_input});
        components.fake_draft_model->setOutputs({proposal_output});

        GptModelInputs target_input;
        target_input.combo_tokens      = torch::tensor(target_tokens[round], i32);
        target_input.input_lengths     = torch::tensor(target_lengths[round], i32);
        target_input.prefix_lengths    = torch::tensor(prefixes[round], i32);
        target_input.lm_output_indexes = torch::arange(packed_rows, i32);
        std::vector<float> features;
        for (int64_t row = 0; row < packed_rows; ++row) {
            for (int64_t layer = 0; layer < 3; ++layer) {
                for (int64_t channel = 0; channel < 2; ++channel) {
                    features.push_back(static_cast<float>((round + 1) * 10000 + (row_requests[round][row] + 1) * 1000
                                                          + row_positions[round][row] * 100
                                                          + target_tokens[round][row] * 10 + layer * 2 + channel));
                }
            }
        }
        auto aux = torch::tensor(features, f32).reshape({packed_rows, aux_width});
        expected_aux.push_back(aux.clone());
        GptModelOutputs target_output;
        // Distinct row distributions detect using dense offsets directly on
        // packed rows, including when prefix allocation flips next round.
        target_output.logits =
            torch::tensor(round == 0 ?
                              std::vector<float>{
                                  0.f, 3.f, -2.f, 1.f, 4.f, 1.f, 0.f, -1.f, -3.f, 0.f, 2.f, 4.f, 2.f, -1.f, 3.f, 0.f} :
                              std::vector<float>{
                                  1.f, -2.f, 4.f, 2.f, 0.f, 5.f, -1.f, 3.f, 3.f, 1.f, -2.f, 0.f, -1.f, 2.f, 0.f, 5.f},
                          f32)
                .reshape({packed_rows, vocab});
        target_output.hidden_states            = torch::full({packed_rows, 2}, -100.f - round, f32);
        target_output.all_hidden_states        = target_output.hidden_states;
        target_output.mtp_target_hidden_states = aux;
        components.fake_target_model->setInputs({target_input});
        components.fake_target_model->setOutputs({target_output});

        auto commit_input               = target_input;
        commit_input.last_hidden_states = expected_aux.back();
        components.fake_draft_prefill_model->setInputs({commit_input});
        GptModelOutputs commit_output;
        commit_output.hidden_states = torch::zeros({packed_rows, 2}, f32);
        components.fake_draft_prefill_model->setOutputs({commit_output});

        // Sampling uses packed logits; Sampler::forward returns dense outputs
        // before rejection and logprobs consume them.
        components.fake_sampler->setInputs({SamplerInputs{target_output.logits}});
        SamplerOutput sampled;
        sampled.token_ids = torch::full({packed_rows, 1}, 3, i32);
        sampled.all_probs = torch::softmax(target_output.logits * 0.5f, -1);
        components.fake_sampler->setOutputs({sampled});
        spec::SpeculativeSamplerOutput accepted;
        accepted.accept_len_cpu    = torch::tensor(target_lengths[round], torch::kInt32);
        accepted.accept_len        = accepted.accept_len_cpu.to(torch::kCUDA);
        accepted.accept_tokens_cpu = torch::tensor(round == 0 ? std::vector<int32_t>{1, 1, 3, 0, 3, 0, 0, 0} :
                                                                std::vector<int32_t>{3, 0, 0, 0, 1, 1, 3, 0},
                                                   torch::kInt32)
                                         .reshape({batch, gamma + 1});
        accepted.accept_tokens = accepted.accept_tokens_cpu.to(torch::kCUDA);
        components.fake_speculative_sampler->setOutputs({accepted});
        const auto packed_logprobs = torch::log_softmax(target_output.logits * 0.5f, -1).cpu();
        int64_t    packed_offset   = 0;
        for (int64_t request = 0; request < batch; ++request) {
            const int64_t count = target_lengths[round][request];
            const auto    rows  = packed_logprobs.narrow(0, packed_offset, count);
            const auto    ids   = accepted.accept_tokens_cpu.select(0, request).narrow(0, 0, count).to(torch::kLong);
            expected_token_logprobs[round][request]  = rows.gather(1, ids.unsqueeze(1)).reshape({1, count});
            const auto top                           = rows.topk(2, -1, true, true);
            expected_top_logprobs[round][request]    = std::get<0>(top).reshape({1, count, 2});
            expected_top_logprob_ids[round][request] = std::get<1>(top).to(torch::kInt32).reshape({1, count, 2});
            packed_offset += count;
        }
    }
    auto require_packed = [](const GptModelInputs& inputs) { EXPECT_TRUE(inputs.is_packed_target_verify); };
    components.fake_target_model->setInputObserver(require_packed);
    components.fake_draft_prefill_model->setInputObserver(require_packed);
    auto* target_model   = components.fake_target_model.get();
    auto* proposal_model = components.fake_draft_model.get();
    auto* commit_model   = components.fake_draft_prefill_model.get();
    auto* sampler        = components.fake_sampler.get();
    setupFakeModels(&executor,
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler),
                    std::move(components.fake_draft_prefill_model));
    for (size_t round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);
        const auto status = executor.process(streams);
        ASSERT_TRUE(status.ok()) << status.ToString();
        executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        checkTensorEqual(target_model->getMtpTargetHiddenStates(packed_rows), stale_hidden.narrow(0, 0, packed_rows));
        EXPECT_FALSE(torch::equal(expected_aux[round], stale_hidden.narrow(0, 0, packed_rows)));
        int64_t request = 0;
        for (const auto& stream : streams) {
            ASSERT_FALSE(stream->hasError());
            ASSERT_TRUE(stream->getTokenLogProbs().defined());
            EXPECT_FALSE(stream->getTokenLogProbs().is_cuda());
            const int64_t offset = round == 0 ? 0 : target_lengths[0][request];
            const int64_t count  = target_lengths[round][request];
            EXPECT_TRUE(torch::allclose(stream->getTokenLogProbs().narrow(1, offset, count),
                                        expected_token_logprobs[round][request],
                                        1e-5,
                                        1e-5));
            EXPECT_TRUE(torch::allclose(
                stream->getTopLogProbs().narrow(1, offset, count), expected_top_logprobs[round][request], 1e-5, 1e-5));
            EXPECT_TRUE(torch::equal(stream->getTopLogprobTokenIds().narrow(1, offset, count),
                                     expected_top_logprob_ids[round][request]));
            ++request;
        }
    }
    if (adaptive) {
        ASSERT_FALSE(executor.dspark_budget_observations_.empty());
        executor.dspark_budget_observations_.back().ready_event->synchronize();
        executor.consumeDSparkBudgetObservations();
        EXPECT_TRUE(executor.dspark_budget_observations_.empty());
        EXPECT_EQ(executor.dspark_last_budget_, 1);
        EXPECT_EQ(executor.dspark_verify_budget_, 2);
    }
    EXPECT_EQ(target_model->forwardCount(), 2u);
    EXPECT_EQ(proposal_model->forwardCount(), 2u);
    EXPECT_EQ(commit_model->forwardCount(), 2u);
    EXPECT_EQ(sampler->forwardCount(), 2u);
    EXPECT_EQ(streams.front()->getCompleteTokenIds()->completeTokenIdsVec(0), (std::vector<int>{0, 1, 2, 1, 1, 3, 3}));
    EXPECT_EQ(streams.back()->getCompleteTokenIds()->completeTokenIdsVec(0), (std::vector<int>{0, 1, 2, 3, 1, 1, 3}));
}

#if USING_CUDA
TEST_F(MtpExecutorTest, testMainThreadWaitDSparkNgramPendingSeedAndSlotRetirement) {
    constexpr int         n = 5, width = 7;
    MtpExecutorTestConfig config;
    config.sp_type                    = SP_TYPE_DSPARK;
    config.role_type                  = RoleType::DECODE;
    config.gen_num_per_cycle          = n;
    config.dspark_mask_token_id       = 0;
    config.dspark_ngram_width         = width;
    config.vocab_size_override        = 16;
    config.max_seq_len                = 64;
    config.packed_dspark_budget       = 5.0;
    config.dspark_draft_rows_by_batch = {0, 5};
    auto  components                  = createMtpExecutorComponents(config);
    auto& executor                    = *components.executor;
    auto  pool                        = executor.dspark_ngram_pool_;
    ASSERT_EQ(pool->slot_count, 1);
    const auto                         i32 = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
    const std::array<torch::Tensor, 2> pending_neural{torch::tensor({{1, 2, 3, 4, 5}}, i32),
                                                      torch::tensor({{11, 12, 13, 14, 15}}, i32)};
    const auto                         next_neural = torch::tensor({{4, 5, 9, 11, 12}}, i32);
    const auto                         rates       = torch::ones({1, n}, i32.dtype(torch::kFloat32));
    std::array<torch::Tensor, 2>       packets{torch::tensor({{1, 2, 3, 4, 5, 9, 0, 0}}, i32),
                                         torch::tensor({{11, 12, 13, 14, 15, 8, 0, 0}}, i32)};
    std::array<torch::Tensor, 2>       accepted_lengths{torch::tensor({6}, i32), torch::tensor({6}, i32)};
    auto                               stream = createContextStream(components.model_config,
                                      components.runtime_config,
                                      components.resource_context,
                                                                    {0, 1, 2, 3, 4, 5, 6, 7, 8},
                                      48);
    auto                               sp     = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp->tokens                                = torch::empty({1, 1}, torch::kInt32);
    stream->setSPOutputBuffer(sp);
    torch::Tensor ids, scores, lengths;
    // Warm Torch's strided copy/fill on the real miss path before parking a CUDA callback.
    // Lazy driver module initialization can otherwise wait for the callback itself.
    {
        DSparkNgramRound warm;
        pool->extend(warm, {}, pending_neural.front(), rates, 0, ids, scores, lengths);
        cuda_graph::graphGetCurrentStream().synchronize();
    }
    auto gate = std::make_unique<ScopedMetricsStreamGate>(cuda_graph::toGraphStream(pool->seed_stream));
    executor.stageDSparkNgramPrompt(stream);
    ASSERT_TRUE(stream->dsparkNgramState());
    EXPECT_EQ(stream->dsparkNgramState()->seeded_end, 9);
    stream->specUpdate({torch::tensor({{9}}, torch::kInt32), 1, -1, {}, {}});
    executor.admitDSparkNgramHistory(stream);
    EXPECT_EQ(stream->dsparkNgramState()->seeded_end, 10);
    for (size_t i = 0; i < packets.size(); ++i) {
        DSparkNgramRound pending;
        pool->extend(pending, {stream->dsparkNgramState()}, pending_neural[i], rates, 0, ids, scores, lengths);
        ASSERT_TRUE(pending.ready.empty());
        ASSERT_EQ(pending.pending.size(), 1u);
        EXPECT_EQ(pending.max_pending_rounds, static_cast<int64_t>(i + 1));
        pool->append(pending, packets[i], accepted_lengths[i]);
        // The side stream has not consumed the sampled packet. Its allocator record must outlive these views.
        packets[i]          = torch::Tensor();
        accepted_lengths[i] = torch::Tensor();
    }
    EXPECT_FALSE(gate->timedOut());
    gate->release();
    checkTensorEqual(lengths, torch::tensor({n}, i32));
    stream->dsparkNgramState()->ready->synchronize();
    {
        // The key spans both accepted packets, including the first packet's correction/bonus (9).
        DSparkNgramRound ready;
        pool->extend(ready, {stream->dsparkNgramState()}, next_neural, rates, 0, ids, scores, lengths);
        EXPECT_EQ(ready.max_pending_rounds, 0);
        ASSERT_EQ(ready.ready.size(), 1u);
        EXPECT_TRUE(ready.pending.empty());
        checkTensorEqual(lengths, torch::tensor({width}, i32));
        checkTensorEqual(ids, torch::tensor({{4, 5, 9, 11, 12, 13, 14}}, i32));
    }
    pool->slots[0].last_use->synchronize();
    stream.reset();
    // A cancelled RPC can release its lease while CUDA still reads the pinned prompt. Its slot
    // stays unavailable until the seed completes, then the next owner receives a fresh epoch.
    auto cancelled = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {3, 4}, 32);
    gate = std::make_unique<ScopedMetricsStreamGate>(cuda_graph::toGraphStream(pool->seed_stream));
    executor.stageDSparkNgramPrompt(cancelled);
    ASSERT_TRUE(cancelled->dsparkNgramState());
    auto old_epoch = cancelled->dsparkNgramState()->epoch;
    cancelled.reset();
    EXPECT_FALSE(pool->acquire());
    EXPECT_FALSE(gate->timedOut());
    gate->release();
    pool->slots[0].last_use->synchronize();
    // Zero means unowned and UINT64_MAX is quarantined. Neither is a valid lease epoch.
    pool->next_epoch.store(UINT64_MAX);
    auto replacement = pool->acquire();
    ASSERT_TRUE(replacement);
    EXPECT_EQ(replacement->id, 0);
    EXPECT_EQ(replacement->epoch, 1u);
    EXPECT_EQ(replacement->pending_rounds, 0);
    EXPECT_NE(replacement->epoch, old_epoch);
    EXPECT_FALSE(pool->acquire());
}

TEST_F(MtpExecutorTest, testMainThreadWaitDSparkNgramZeroBudget) {
    constexpr int64_t     n = 5, width = 8, vocab = 16;
    MtpExecutorTestConfig config;
    config.sp_type                    = SP_TYPE_DSPARK;
    config.role_type                  = RoleType::DECODE;
    config.gen_num_per_cycle          = n;
    config.dspark_mask_token_id       = 0;
    config.vocab_size                 = vocab;
    config.packed_dspark_budget       = 0;
    config.dspark_ngram_width         = width;
    config.vocab_size_override        = vocab;
    config.max_seq_len                = 64;
    config.dspark_draft_rows_by_batch = {0, 0};
    auto  components                  = createMtpExecutorComponents(config);
    auto& executor                    = *components.executor;
    ASSERT_EQ(executor.dspark_ngram_pool_->slot_count, 0);
    EXPECT_FALSE(executor.dspark_ngram_pool_->storage.defined());
    EXPECT_FALSE(executor.dspark_ngram_pool_->pinned.defined());
    EXPECT_FALSE(executor.dspark_ngram_pool_->seed_scratch.defined());
    const auto i32  = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto f32  = i32.dtype(torch::kFloat32);
    auto       real = createContextStream(
        components.model_config, components.runtime_config, components.resource_context, {2, 1}, 64);
    real->generateConfig()->top_k     = 1;
    real->generateConfig()->do_sample = false;
    auto idle                         = MtpExecutor::createMinFakeDecodeStream(
        width, components.model_config, components.runtime_config, components.resource_context, vocab, true);
    ASSERT_EQ(idle->getSPOutputBuffer()->propose_step, width);
    ASSERT_EQ(idle->getMtpAsyncDeviceState().accept_tokens_gpu.sizes().vec(), (std::vector<int64_t>{1, width + 1}));
    GptModelOutputs proposal;
    proposal.logits                          = torch::zeros({n, vocab}, f32);
    proposal.dspark_confidence_hidden_logits = torch::zeros({n, 1}, f32);
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->setOutputs({proposal, proposal});
    executor.setDraftModel(std::move(components.fake_draft_model));
    executor.setTargetModel(std::move(components.fake_target_model));
    executor.setDraftPrefillModel(std::move(components.fake_draft_prefill_model));
    for (const auto& stream : {real, idle}) {
        executor.admitDSparkNgramHistory(stream);
        EXPECT_FALSE(stream->dsparkNgramState());
        GptModelInputs input;
        input.is_fake_stream = stream->isFakeStream();
        input.combo_tokens   = torch::zeros({n}, i32);
        input.input_lengths  = torch::full({1}, n, i32);
        input.prefix_lengths = torch::ones({1}, i32);
        DSparkRoundState round;
        round.anchors        = torch::tensor({1}, i32);
        round.committed_ends = input.prefix_lengths;
        SamplerOutput draft;
        int64_t       elapsed_us = 0;
        auto          plan       = executor.runDSparkProposal(input, StreamGroups({stream}), round, draft, elapsed_us);
        ASSERT_TRUE(plan.ngram.ready.empty() && plan.ngram.pending.empty());
        ASSERT_EQ(plan.draft_budget, 0);
        ASSERT_EQ(draft.token_ids.sizes().vec(), (std::vector<int64_t>{1, width}));
        if (stream->isFakeStream()) {
            checkTensorEqual(draft.valid_draft_lengths, torch::zeros({1}, i32));
            continue;
        }
        checkTensorEqual(draft.candidate_lengths, torch::full({1}, n, i32));
        GptModelInputs target_input;
        auto           packed = prepareDSparkBoundedTargetVerifyModelInput(width,
                                                                 round,
                                                                 target_input,
                                                                 draft.token_ids,
                                                                 draft.confidence_rates,
                                                                 plan.stable_order,
                                                                 plan.draft_budget,
                                                                 executor.buffer_holder_,
                                                                 draft.valid_draft_lengths,
                                                                 &draft.token_ids,
                                                                 true,
                                                                 draft.candidate_lengths);
        ASSERT_EQ(packed.packed_to_dense.numel(), 1);
        checkTensorEqual(target_input.combo_tokens, round.anchors);
        checkTensorEqual(draft.valid_draft_lengths, torch::zeros({1}, i32));
        SamplerOutput target;
        target.token_ids = torch::full({width + 1, 1}, 3, i32);
        target.all_probs = torch::zeros({1, width + 1, vocab}, f32);
        target.all_probs.select(2, 3).fill_(1);
        auto accepted = executor.speculative_sampler_->forward({stream}, draft, target);
        checkTensorEqual(accepted.accept_len, torch::ones({1}, i32));
        checkTensorEqual(accepted.accept_tokens.narrow(1, 0, 1), torch::full({1, 1}, 3, i32));
    }
}

TEST_F(MtpExecutorTest, testMainThreadWaitDSparkNgramTwoReorderedRounds) {
    // First execute the complete path, including metrics on their side stream. CUDA lazy module
    // loading may wait for all streams, so a callback parked during a cold launch cannot measure
    // overlap. Fresh requests on the warmed path exercise the actual bookkeeping dependency.
    runDSparkNgramTwoReorderedRounds(/*gate_bookkeeping=*/false);
    runDSparkNgramTwoReorderedRounds(/*gate_bookkeeping=*/true);
}

void MtpExecutorTest::runDSparkNgramTwoReorderedRounds(bool gate_bookkeeping) {
    constexpr int64_t     n = 5, width = 7, vocab = 16;
    MtpExecutorTestConfig config;
    config.sp_type                    = SP_TYPE_DSPARK;
    config.dspark_mask_token_id       = 0;
    config.gen_num_per_cycle          = n;
    config.vocab_size                 = vocab;
    config.role_type                  = RoleType::DECODE;
    config.packed_dspark_budget       = 3.5;
    config.dspark_ngram_width         = width;
    config.vocab_size_override        = vocab;
    config.max_seq_len                = 64;
    config.dspark_draft_rows_by_batch = {0, 4, 7};
    auto  components                  = createMtpExecutorComponents(config);
    auto& executor                    = *components.executor;
    ASSERT_EQ(executor.propose_step_, n);
    ASSERT_EQ(executor.verify_width_, width);
    const auto f32     = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto i32     = f32.dtype(torch::kInt32);
    auto       handoff = [&](int64_t id, const std::vector<int>& prompt) {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, prompt, 64);
        stream->generateInput()->request_id = id;
        stream->generateConfig()->do_sample = false;
        stream->generateConfig()->top_k     = 1;
        auto sp_buffer                      = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buffer->tokens                   = torch::empty({1, 1}, torch::kInt32);
        stream->setSPOutputBuffer(sp_buffer);
        stream->specUpdate({torch::tensor({{9}}, torch::kInt32), 1, -1, {}, {}});
        executor.admitDSparkNgramHistory(stream);
        return stream;
    };
    auto first                               = handoff(1, {0, 1, 2, 3, 4, 5, 6, 7, 8});
    auto second                              = handoff(2, {13});
    first->generateConfig()->return_logprobs = true;
    const bool device_snapshots              = executor.useDeviceInput() && executor.useStreamAsync();
    if (device_snapshots) {
        // Mimic a resumed request: distinguish the physical and kernel page tables for both streams.
        for (auto& stream : {first, second}) {
            auto state                              = stream->getMtpAsyncDeviceState();
            state.accept_tokens_gpu                 = torch::tensor({{9}}, i32);
            state.accept_len_gpu                    = torch::ones({1}, i32);
            state.next_seq_len_gpu                  = torch::full({1}, stream->seqLength(), i32);
            state.previous_seq_len_upper_bound      = stream->seqLength();
            state.next_seq_len_upper_bound          = stream->seqLength();
            const int marker                        = stream == first ? 1 : 2;
            state.next_kv_cache_block_id_gpu        = torch::full({1, 1, 16}, marker, i32);
            state.next_kv_cache_kernel_block_id_gpu = torch::full({1, 1, 16}, marker + 3, i32);
            stream->setMtpAsyncDeviceState(std::move(state));
        }
    }
    auto idle =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {14}, 64);
    idle->setIsFakeStream(true);
    idle->setIsContextStream(false);
    executor.admitDSparkNgramHistory(idle);
    // Round one matches the prompt. Round two's key [9,1,2,3,4] only exists
    // across the first handoff anchor and the preceding round's accepted output.
    int        staged_round = 0;
    const auto enqueue      = [&](std::vector<int32_t> proposal_ids,
                             std::vector<float>   confidence,
                             std::vector<int32_t> verify_tokens,
                             std::vector<int32_t> verify_lengths,
                             std::vector<int32_t> prefixes,
                             std::vector<int32_t> target_ids) {
        const int64_t rows   = verify_tokens.size();
        const auto    logits = [&](const std::vector<int32_t>& ids) {
            auto scores = torch::zeros({static_cast<int64_t>(ids.size()), vocab}, f32);
            scores.scatter_(1, torch::tensor(ids, i32).to(torch::kLong).unsqueeze(1), 30.0);
            return scores;
        };
        GptModelOutputs proposal;
        proposal.logits                          = logits(proposal_ids);
        proposal.dspark_confidence_hidden_logits = torch::tensor(confidence, f32).reshape({-1, 1});
        components.fake_draft_model->setOutputs({proposal});
        GptModelInputs verify;
        verify.combo_tokens      = torch::tensor(verify_tokens, i32);
        verify.input_lengths     = torch::tensor(verify_lengths, i32);
        verify.prefix_lengths    = torch::tensor(prefixes, i32);
        verify.lm_output_indexes = torch::arange(rows, i32);
        if (device_snapshots) {
            const auto a             = staged_round == 0 ? first : second;
            const auto b             = staged_round == 0 ? second : first;
            verify.kv_cache_block_id = torch::cat({a->getNextKVCacheBlockIdGpu(), b->getNextKVCacheBlockIdGpu()}, 1);
            verify.kv_cache_kernel_block_id =
                torch::cat({a->getNextKVCacheKernelBlockIdGpu(), b->getNextKVCacheKernelBlockIdGpu()}, 1);
            ++staged_round;
        }
        GptModelOutputs target;
        target.logits                   = logits(target_ids);
        target.all_hidden_states        = torch::zeros({rows, 2}, f32);
        target.mtp_target_hidden_states = target.all_hidden_states;
        components.fake_target_model->setInputs({verify});
        components.fake_target_model->setOutputs({target});
        components.fake_sampler->setInputs({SamplerInputs{target.logits}});
        SamplerOutput sampled;
        sampled.token_ids = torch::tensor(target_ids, i32).reshape({rows, 1});
        sampled.all_probs = torch::softmax(target.logits, -1);
        components.fake_sampler->setOutputs({sampled});
        verify.last_hidden_states = target.all_hidden_states;
        components.fake_draft_prefill_model->setInputs({verify});
        GptModelOutputs commit;
        commit.hidden_states = target.all_hidden_states;
        components.fake_draft_prefill_model->setOutputs({commit});
    };
    enqueue({1, 2, 3, 4, 5, 1, 2, 3, 4, 5},
            {60, 60, 60, 60, 60, -60, -60, -60, -60, -60},
            {9, 1, 2, 3, 4, 5, 6, 7, 9},
            {8, 1},
            {9, 1},
            {1, 2, 3, 4, 5, 6, 7, 9, 9});
    enqueue({9, 1, 2, 3, 4, 9, 1, 2, 3, 4},
            {-60, -60, -60, -60, -60, 60, 60, 60, 60, 60},
            {9, 9, 9, 1, 2, 3, 4, 5, 6},
            {1, 8},
            {2, 17},
            {9, 9, 1, 2, 3, 4, 5, 6, 10});
    GptModelOutputs idle_proposal;
    idle_proposal.logits                          = torch::zeros({n, vocab}, f32);
    idle_proposal.dspark_confidence_hidden_logits = torch::zeros({n, 1}, f32);
    components.fake_draft_model->setOutputs({idle_proposal});

    // The worker publishes CPU logprobs before it updates either stream. Delay only its own GPU stream:
    // the actual rejection and final draft events must still be free to release target/commit dependencies.
    class GatedRejectionSampler: public spec::SpeculativeSampler {
    public:
        GatedRejectionSampler(size_t neural, size_t verify, torch::Stream worker_stream):
            spec::SpeculativeSampler({}, neural, verify), worker_stream_(worker_stream) {}
        spec::SpeculativeSamplerOutput
        forward(const std::list<GenerateStreamPtr>& streams, SamplerOutput& draft, SamplerOutput& target) override {
            auto output = spec::SpeculativeSampler::forward(streams, draft, target);
            if (!gate)
                gate = std::make_unique<ScopedMetricsStreamGate>(cuda_graph::toGraphStream(worker_stream_));
            return output;
        }
        torch::Stream                            worker_stream_;
        std::unique_ptr<ScopedMetricsStreamGate> gate;
    };
    int        target_calls      = 0;
    const bool delay_bookkeeping = gate_bookkeeping && executor.useStreamAsync() && executor.useDropBroadSync();
    if (delay_bookkeeping) {
        auto sampler = std::make_unique<GatedRejectionSampler>(n, width, executor.spec_bookkeeping_runner_.stream());
        components.fake_target_model->setForwardObserver([&target_calls, &first, sampler = sampler.get()] {
            if (++target_calls == 2) {
                ASSERT_TRUE(sampler->gate);
                EXPECT_TRUE(sampler->gate->checkAndRelease([&] {
                    EXPECT_TRUE(first->hasPendingAsyncBookkeeping());
                    EXPECT_EQ(first->seqLength(), 10);
                })) << "second target waited for the first round's bookkeeping";
            }
        });
        executor.setSpeculativeSampler(std::move(sampler));
    }
    components.fake_draft_model->setSkipInputCheck(true);
    executor.setTargetModel(std::move(components.fake_target_model));
    executor.setDraftModel(std::move(components.fake_draft_model));
    executor.setDraftPrefillModel(std::move(components.fake_draft_prefill_model));
    executor.setSampler(std::move(components.fake_sampler));
    // This case checks strong hits. The separate delayed-seed case exercises our nonblocking first use.
    first->dsparkNgramState()->ready->synchronize();
    second->dsparkNgramState()->ready->synchronize();
    const auto a = executor.process({first, second});
    ASSERT_TRUE(a.ok()) << a.ToString();
    const auto b = executor.process({idle, second, first});
    ASSERT_TRUE(b.ok()) << b.ToString();
    executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
    GptModelInputs idle_input;
    idle_input.combo_tokens   = torch::zeros({n}, i32);
    idle_input.input_lengths  = torch::full({1}, n, i32);
    idle_input.prefix_lengths = torch::zeros({1}, i32);
    idle_input.is_fake_stream = true;
    DSparkRoundState idle_round;
    idle_round.anchors = torch::zeros({1}, i32);
    SamplerOutput idle_draft;
    int64_t       elapsed = 0;
    auto idle_plan = executor.runDSparkProposal(idle_input, StreamGroups({idle}), idle_round, idle_draft, elapsed);
    EXPECT_EQ(idle_plan.draft_budget, 4);
    EXPECT_TRUE(idle_plan.ngram.ready.empty() && idle_plan.ngram.pending.empty());
    checkTensorEqual(idle_draft.valid_draft_lengths, torch::tensor({4}, i32));
    checkTensorEqual(idle_draft.token_ids, torch::zeros({1, width}, i32));
    ASSERT_TRUE(first->getTokenLogProbs().defined());
    EXPECT_TRUE(first->getTokenLogProbs().device().is_cpu());
    if (delay_bookkeeping) {
        EXPECT_EQ(target_calls, 2);
    }
    EXPECT_FALSE(idle->dsparkNgramState());
    EXPECT_NE(first->dsparkNgramState()->id, second->dsparkNgramState()->id);
    EXPECT_EQ(first->completeTokenIdsVec(),
              (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 9, 9, 1, 2, 3, 4, 5, 6, 10}));
    EXPECT_EQ(second->completeTokenIdsVec(), (std::vector<int>{13, 9, 9, 9}));
    // Queued requests over the concurrency limit run without an index. Releasing a request
    // returns its slot even if the next request has the same external ID.
    auto overflow = handoff(3, {15});
    EXPECT_FALSE(overflow->dsparkNgramState());
    auto old_epoch = first->dsparkNgramState()->epoch;
    auto old_slot  = first->dsparkNgramState()->id;
    executor.dspark_ngram_pool_->slots[old_slot].last_use->synchronize();
    first.reset();
    auto replacement = handoff(1, {14});
    ASSERT_TRUE(replacement->dsparkNgramState());
    EXPECT_EQ(replacement->dsparkNgramState()->id, old_slot);
    EXPECT_NE(replacement->dsparkNgramState()->epoch, old_epoch);
    EXPECT_NE(replacement->dsparkNgramState()->id, second->dsparkNgramState()->id);
}
#endif

TEST_F(MtpExecutorTest, testDSparkPackedCommitPrefersExplicitAuxOverNormalizedAndStaleHiddenTwoRounds) {
    runDSparkPackedCommitScenario(/*adaptive=*/false);
}

TEST_F(MtpExecutorTest, testDSparkAdaptivePackedTargetAndCommitUseChosenBudgetAcrossTwoRounds) {
    // Configured b=2 would produce six target/commit rows. The learned b=1
    // must instead retain the four-row target/aux/commit contract in both rounds.
    runDSparkPackedCommitScenario(/*adaptive=*/true);
}

TEST_F(MtpExecutorTest, testDSparkGammaThreeSpecLogitsVerifyRunsOnAsyncWorker) {
    runDSparkSpecLogitsScenario(std::nullopt);
}

TEST_F(MtpExecutorTest, testDSparkOffObserveAndFullBudgetPreserveTwoRoundDecodeAndHiddenHandoff) {
    constexpr int64_t batch = 2, gamma = 3, vocab = 4, rows = batch * (gamma + 1), aux_width = 6;
    struct Scenario {
        const char* mode;
        bool        packed;
    };
    for (const auto& scenario :
         {Scenario{"off", false}, Scenario{"observe", false}, Scenario{"bounded", false}, Scenario{"bounded", true}}) {
        SCOPED_TRACE(::testing::Message() << "mode=" << scenario.mode << " packed=" << scenario.packed);
        MtpExecutorTestConfig config;
        config.vocab_size           = vocab;
        config.vocab_size_override  = vocab;
        config.sp_type              = SP_TYPE_DSPARK;
        config.dspark_mask_token_id = 0;
        config.gen_num_per_cycle    = gamma;
        config.role_type            = RoleType::DECODE;
        auto       components       = createMtpExecutorComponents(config);
        auto&      executor         = *components.executor;
        const auto f32              = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        const auto i32              = f32.dtype(torch::kInt32);
        const bool confidence       = std::string(scenario.mode) != "off";
        if (confidence) {
            executor.dspark_confidence_mode_ = scenario.mode;
            executor.dspark_confidence_head_ = torch::zeros({1, 2}, f32);
            executor.dspark_verify_budget_   = std::string(scenario.mode) == "bounded" ? gamma : -1;
            executor.dspark_packed_verify_   = scenario.packed;
        }

        std::list<GenerateStreamPtr> streams;
        for (int64_t request = 0; request < batch; ++request) {
            auto stream = createContextStream(
                components.model_config, components.runtime_config, components.resource_context, {0, 1});
            stream->generateInput()->request_id   = request + 1;
            stream->generateConfig()->do_sample   = false;
            stream->generateConfig()->temperature = 0.0f;
            auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_buffer->propose_step               = gamma;
            sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
            stream->setSPOutputBuffer(sp_buffer);
            stream->specUpdate({torch::tensor({{2}}, torch::kInt32), 1, -1, {}, {}});
            streams.push_back(std::move(stream));
        }

        // The real samplers accept 4/2 tokens in round one and 1/4 in round
        // two. Neither low observed confidence nor a full verification budget
        // may alter those choices or the following proposal's anchor/prefix.
        const std::array<std::vector<int32_t>, 2> anchors        = {{{2, 2}, {3, 2}}};
        const std::array<std::vector<int32_t>, 2> prefixes       = {{{2, 2}, {6, 4}}};
        const std::array<std::vector<int32_t>, 2> target_choices = {
            {{1, 1, 1, 3, 1, 2, 1, 0}, {2, 1, 1, 0, 1, 1, 1, 0}}};
        const std::array<std::array<std::vector<int>, batch>, 2> expected_tokens = {{
            {{{0, 1, 2, 1, 1, 1, 3}, {0, 1, 2, 1, 2}}},
            {{{0, 1, 2, 1, 1, 1, 3, 2}, {0, 1, 2, 1, 2, 1, 1, 1, 0}}},
        }};
        const auto stale_hidden = torch::full({rows, aux_width}, -300.f, f32);
        components.fake_target_model->setMtpTargetHiddenStates(stale_hidden);
        for (size_t round = 0; round < 2; ++round) {
            GptModelInputs proposal_input;
            proposal_input.combo_tokens      = torch::tensor({anchors[round][0], 0, 0, anchors[round][1], 0, 0}, i32);
            proposal_input.input_lengths     = torch::full({batch}, gamma, i32);
            proposal_input.prefix_lengths    = torch::tensor(prefixes[round], i32);
            proposal_input.lm_output_indexes = torch::arange(batch * gamma, i32);
            GptModelOutputs proposal_output;
            proposal_output.logits = torch::tensor({0.f, 10.f, 0.f, 0.f}, f32).repeat({batch * gamma, 1});
            if (confidence) {
                proposal_output.dspark_confidence_hidden_logits = torch::full({batch * gamma, 1}, -60.f, f32);
            }
            components.fake_draft_model->setInputs({proposal_input});
            components.fake_draft_model->setOutputs({proposal_output});

            GptModelInputs target_input;
            target_input.combo_tokens   = torch::tensor({anchors[round][0], 1, 1, 1, anchors[round][1], 1, 1, 1}, i32);
            target_input.input_lengths  = torch::full({batch}, gamma + 1, i32);
            target_input.prefix_lengths = torch::tensor(prefixes[round], i32);
            target_input.lm_output_indexes = torch::arange(rows, i32);
            GptModelOutputs target_output;
            target_output.logits = torch::zeros({rows, vocab}, f32);
            target_output.logits.scatter_(
                1, torch::tensor(target_choices[round], i32.dtype(torch::kLong)).unsqueeze(1), 10.f);
            // Distinguish every request, row and auxiliary channel across
            // rounds; normalized hidden and the legacy getter are poison.
            target_output.mtp_target_hidden_states =
                torch::arange(rows * aux_width, f32).reshape({rows, aux_width}) + (round + 1) * 1000;
            target_output.hidden_states     = torch::full({rows, 2}, -100.f - round, f32);
            target_output.all_hidden_states = target_output.hidden_states;
            components.fake_target_model->setInputs({target_input});
            components.fake_target_model->setOutputs({target_output});

            auto commit_input               = target_input;
            commit_input.last_hidden_states = target_output.mtp_target_hidden_states.clone();
            components.fake_draft_prefill_model->setInputs({commit_input});
            GptModelOutputs commit_output;
            commit_output.hidden_states = torch::zeros({rows, 2}, f32);
            components.fake_draft_prefill_model->setOutputs({commit_output});
        }
        const auto require_dense = [](const GptModelInputs& input) { EXPECT_FALSE(input.is_packed_target_verify); };
        components.fake_target_model->setInputObserver(require_dense);
        components.fake_draft_prefill_model->setInputObserver(require_dense);
        components.fake_target_model->expectTargetVerify(true);
        components.fake_draft_model->expectTargetVerify(true);
        components.fake_draft_prefill_model->expectTargetVerify(true);
        auto* target_model   = components.fake_target_model.get();
        auto* proposal_model = components.fake_draft_model.get();
        auto* commit_model   = components.fake_draft_prefill_model.get();
        // Keep the constructor's production target and rejection samplers;
        // only neural model execution is replaced by deterministic logits.
        executor.setTargetModel(std::move(components.fake_target_model));
        executor.setDraftModel(std::move(components.fake_draft_model));
        executor.setDraftPrefillModel(std::move(components.fake_draft_prefill_model));
        for (size_t round = 0; round < 2; ++round) {
            SCOPED_TRACE(round);
            const auto status = executor.process(streams);
            ASSERT_TRUE(status.ok()) << status.ToString();
            executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
            size_t request = 0;
            for (const auto& stream : streams) {
                ASSERT_FALSE(stream->hasError());
                EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0), expected_tokens[round][request]);
                ++request;
            }
            checkTensorEqual(target_model->getMtpTargetHiddenStates(rows), stale_hidden);
        }
        EXPECT_EQ(target_model->forwardCount(), 2u);
        EXPECT_EQ(proposal_model->forwardCount(), 2u);
        EXPECT_EQ(commit_model->forwardCount(), 2u);
    }
}

TEST_F(MtpExecutorTest, testDSparkBoundedGrammarCapReplacesBoundaryAndLimitsMetrics) {
    for (int64_t budget : {0, 1, 2, 3}) {
        SCOPED_TRACE(budget);
        runDSparkSpecLogitsScenario(budget);
    }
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

// The confidence head scores the same (proposal hidden, previous-token Markov
// embedding) pair the Markov bias consumes.  Tokens must be unaffected and the
// per-position acceptance rate must match sigmoid(dot / T) evaluated from the
// sampled chain.
TEST_F(MtpExecutorTest, testDSparkConfidenceHeadMatchesReferenceAndKeepsTokens) {
    constexpr int32_t gamma       = 3;
    constexpr int32_t vocab_size  = 4;
    constexpr int32_t hidden_dim  = 4;
    constexpr int32_t markov_rank = 2;
    constexpr double  temperature = 0.75;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample = false;
    StreamGroups stream_groups({stream});

    auto cuda_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto cuda_int   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto base_logits =
        torch::tensor({0.1f, 0.2f, 0.9f, 0.3f, 0.4f, 0.1f, 0.2f, 0.7f, 0.2f, 0.3f, 0.1f, 0.8f}, cuda_float)
            .reshape({gamma, vocab_size});
    auto anchors = torch::tensor({1}, cuda_int);
    auto hidden  = torch::arange(0, gamma * hidden_dim, cuda_float).reshape({gamma, hidden_dim}) / 8.0f;

    auto markov_w1 = torch::arange(0, vocab_size * markov_rank, cuda_float).reshape({vocab_size, markov_rank}) / 16.0f;
    auto markov_w2 = torch::arange(0, vocab_size * markov_rank, cuda_float).reshape({vocab_size, markov_rank}) / 32.0f;
    auto confidence_head_w =
        (torch::arange(0, hidden_dim + markov_rank, cuda_float).reshape({1, hidden_dim + markov_rank}) - 3.0f) / 8.0f;

    components.executor->dspark_markov_w1_              = markov_w1;
    components.executor->dspark_markov_w2_              = markov_w2;
    components.executor->dspark_confidence_head_        = confidence_head_w;
    components.executor->dspark_confidence_temperature_ = temperature;

    auto hidden_logits = hidden.mm(confidence_head_w.narrow(1, 0, hidden_dim).transpose(0, 1));
    auto output        = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors, hidden_logits);

    ASSERT_TRUE(output.confidence_rates.defined());
    EXPECT_TRUE(output.confidence_rates.is_cuda());
    EXPECT_EQ(torch::kFloat32, output.confidence_rates.scalar_type());
    EXPECT_EQ((std::vector<int64_t>{1, gamma}), output.confidence_rates.sizes().vec());

    // Tokens stay greedy-argmax regardless of the confidence head.
    EXPECT_TRUE(torch::equal(output.token_ids.cpu(), torch::tensor({{2, 3, 3}}, torch::kInt32)));

    // Rebuild the sampled chain the walk used: step 0 is conditioned on the
    // anchor, step s>0 on the token sampled at s-1 (no d2t remap here).
    auto w_hidden = confidence_head_w.reshape({-1}).narrow(0, 0, hidden_dim).reshape({hidden_dim, 1});
    auto w_markov = confidence_head_w.reshape({-1}).narrow(0, hidden_dim, markov_rank).reshape({markov_rank, 1});
    auto tokens   = output.token_ids.to(torch::kLong).reshape({gamma});
    auto previous = anchors.to(torch::kLong).reshape({1});
    for (int32_t step = 0; step < gamma; ++step) {
        auto embedding   = markov_w1.index_select(0, previous);
        auto markov_part = embedding.mm(w_markov);
        auto logit       = hidden.select(0, step).reshape({1, hidden_dim}).mm(w_hidden) + markov_part;
        auto expected    = torch::sigmoid((logit / temperature).clamp(-60.0, 60.0)).reshape({});
        EXPECT_TRUE(torch::allclose(output.confidence_rates[0][step], expected, 1e-6, 1e-6))
            << "step " << step << " got " << output.confidence_rates[0][step].item<float>() << " expected "
            << expected.item<float>();
        previous = tokens.select(0, step).reshape({1});
    }
    // Without the head the sampler must not fabricate predictions, and the
    // executor only forwards the projected hidden when the weight is loaded.
    components.executor->dspark_confidence_head_ = torch::Tensor();
    auto plain = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);
    EXPECT_FALSE(plain.confidence_rates.defined());
}

TEST_F(MtpExecutorTest, testDSparkDraftAppliesRequestTopKAndTopPToSampledQ) {
    constexpr int32_t     gamma = 2, vocab_size = 4;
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
    stream->generateConfig()->temperature = 1.0f;
    StreamGroups stream_groups({stream});

    auto logits      = torch::tensor({2.0f, 1.0f, 0.0f, -1.0f}, torch::kFloat32).to(torch::kCUDA);
    auto base_logits = logits.repeat({gamma, 1});
    auto anchors     = torch::tensor({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    auto full_q      = torch::softmax(logits, -1);
    auto expected    = full_q.clone();
    expected.slice(0, 2).zero_();
    expected.div_(expected.sum());

    for (const auto& [top_k, top_p] : std::vector<std::pair<int, float>>{{0, 0.8f}, {2, 1.0f}, {2, 0.8f}}) {
        stream->generateConfig()->top_k = top_k;
        stream->generateConfig()->top_p = top_p;
        auto output                     = components.executor->sampleDSparkDraft(stream_groups, base_logits, anchors);
        EXPECT_TRUE(torch::allclose(output.all_probs[0][0], expected, 1e-5, 1e-6));
        EXPECT_TRUE(torch::allclose(output.all_probs[0][1], expected, 1e-5, 1e-6));
        EXPECT_TRUE(output.token_ids.lt(2).all().item<bool>());
    }

    // Joint filtering uses top-p on the original distribution: top-k first
    // would rescale 0.5 to 0.625 and incorrectly remove the second token.
    stream->generateConfig()->top_k = 2;
    stream->generateConfig()->top_p = 0.55f;
    auto joint_logits =
        torch::tensor({std::log(0.5f), std::log(0.3f), std::log(0.19f), std::log(0.01f)}, torch::kFloat32)
            .to(torch::kCUDA)
            .repeat({gamma, 1});
    auto joint_output   = components.executor->sampleDSparkDraft(stream_groups, joint_logits, anchors);
    auto joint_expected = torch::tensor({0.625f, 0.375f, 0.0f, 0.0f}, torch::kFloat32).to(torch::kCUDA);
    EXPECT_TRUE(torch::allclose(joint_output.all_probs[0][0], joint_expected, 1e-5, 1e-6));
    EXPECT_TRUE(torch::allclose(joint_output.all_probs[0][1], joint_expected, 1e-5, 1e-6));
    EXPECT_TRUE(joint_output.token_ids.lt(2).all().item<bool>());

    // A probability tied at the top-k or top-p cutoff remains in the support.
    auto tied_logits = torch::tensor({std::log(0.4f), std::log(0.3f), std::log(0.3f), std::log(0.01f)}, torch::kFloat32)
                           .to(torch::kCUDA)
                           .repeat({gamma, 1});
    auto tied_expected = torch::tensor({0.4f, 0.3f, 0.3f, 0.0f}, torch::kFloat32).to(torch::kCUDA);
    for (const auto& [top_k, top_p] : std::vector<std::pair<int, float>>{{2, 1.0f}, {0, 0.68f}}) {
        stream->generateConfig()->top_k = top_k;
        stream->generateConfig()->top_p = top_p;
        auto tied_output                = components.executor->sampleDSparkDraft(stream_groups, tied_logits, anchors);
        EXPECT_TRUE(torch::allclose(tied_output.all_probs[0][0], tied_expected, 1e-5, 1e-6));
        EXPECT_TRUE(torch::allclose(tied_output.all_probs[0][1], tied_expected, 1e-5, 1e-6));
        EXPECT_TRUE(tied_output.token_ids.lt(3).all().item<bool>());
    }

    stream->generateConfig()->top_k = 0;
    stream->generateConfig()->top_p = 0.5f;
    auto boundary_logits            = torch::tensor({0.0f, -std::log(2.0f), -std::log(2.0f), -100.0f}, torch::kFloat32)
                               .to(torch::kCUDA)
                               .repeat({gamma, 1});
    auto boundary_output   = components.executor->sampleDSparkDraft(stream_groups, boundary_logits, anchors);
    auto boundary_expected = torch::tensor({1.0f, 0.0f, 0.0f, 0.0f}, torch::kFloat32).to(torch::kCUDA);
    EXPECT_TRUE(torch::allclose(boundary_output.all_probs[0][0], boundary_expected, 1e-5, 1e-6));
    EXPECT_TRUE(torch::allclose(boundary_output.all_probs[0][1], boundary_expected, 1e-5, 1e-6));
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

TEST_F(MtpExecutorTest, testDSparkDraftGreedyRequestsTakePointMassArgmaxTokens) {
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
    // takes its argmax and acceptance requires an exact token match, so the
    // all-greedy batch skips dense q and returns first-argmax proposals.
    {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        stream->generateConfig()->do_sample   = false;
        stream->generateConfig()->temperature = 1.0f;
        StreamGroups stream_groups({stream});

        auto output =
            components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({gamma, vocab_size}), anchors);
        EXPECT_TRUE(output.token_ids_are_point_mass);
        EXPECT_FALSE(output.all_probs.defined());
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
        EXPECT_TRUE(output.token_ids_are_point_mass);
        EXPECT_FALSE(output.all_probs.defined());
        EXPECT_TRUE(torch::equal(output.token_ids.cpu(), expected_q.argmax(-1).to(torch::kInt32).cpu()));
    }
}

TEST_F(MtpExecutorTest, testDSparkDraftTiesStillUseNormalTargetVerification) {
    constexpr int32_t     gamma = 3, vocab_size = 4;
    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);
    auto stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stream->generateConfig()->do_sample = false;
    StreamGroups stream_groups({stream});
    auto         cuda_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto         cuda_int   = cuda_float.dtype(torch::kInt32);
    auto         logits     = torch::zeros({gamma, vocab_size}, cuda_float);
    auto         anchors    = torch::zeros({1}, cuda_int);
    auto         draft      = components.executor->sampleDSparkDraft(stream_groups, logits, anchors);
    ASSERT_TRUE(draft.token_ids_are_point_mass);
    ASSERT_FALSE(draft.all_probs.defined());
    EXPECT_TRUE(draft.token_ids.eq(0).all().item<bool>());
    // Tiny-T softmax is uniform at this tie, so it is not the new point mass.
    EXPECT_TRUE(torch::allclose(torch::softmax(logits / 1.0e-6f, -1), torch::full_like(logits, 0.25f)));
    spec::SpeculativeSampler verifier(torch::Tensor(), gamma);
    for (int rejected : {0, 1, gamma}) {
        SCOPED_TRACE(rejected);
        SamplerOutput target;
        target.token_ids              = torch::zeros({gamma + 1, 1}, cuda_int);
        target.token_ids[rejected][0] = 2;
        target.all_probs              = torch::zeros({1, gamma + 1, vocab_size}, cuda_float)
                               .scatter_(2, target.token_ids.to(torch::kLong).reshape({1, gamma + 1, 1}), 1.0f);
        auto verified = verifier.forward({stream}, draft, target);
        EXPECT_EQ(verified.accept_len.cpu()[0].item<int32_t>(), rejected + 1);
        auto expected         = torch::zeros({1, gamma + 1}, torch::kInt32);
        expected[0][rejected] = 2;
        EXPECT_TRUE(torch::equal(verified.accept_tokens.cpu(), expected));
    }
}

TEST_F(MtpExecutorTest, testDSparkMetricsKeepCompletedBudgetAcrossZeroAndFullWidthRounds) {
    MtpExecutorTestConfig config;
    config.sp_type                   = SP_TYPE_DSPARK;
    config.dspark_mask_token_id      = 0;
    config.gen_num_per_cycle         = 5;
    auto  components                 = createMtpExecutorComponents(config);
    auto& executor                   = *components.executor;
    executor.dspark_confidence_mode_ = "bounded";
    executor.dspark_verify_budget_   = 3;
    auto first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    first->generateInput()->request_id  = 30;
    second->generateInput()->request_id = 10;
    first->generateInput()->priority    = 7;
    second->generateInput()->priority   = 9;
    StreamGroups                   groups({first, second});
    auto                           ready = cuda_graph::makeGraphEvent();
    spec::SpeculativeSamplerOutput sampled;
    sampled.accept_len = torch::tensor({4, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    ready.record(cuda_graph::graphGetCurrentStream());
    MtpMetricsCollector first_metrics;
    executor.collectDecodeMetrics(groups, ready, sampled, first_metrics, 0, {}, {}, 6);
    EXPECT_EQ(first_metrics.sp_engine_collector.verify_budget, 3);
    EXPECT_EQ(first_metrics.sp_engine_collector.decided_draft_token_num, 6);
    EXPECT_EQ(first_metrics.sp_engine_collector.total_accepted_token_num, 0);
    EXPECT_EQ(first_metrics.sp_engine_collector.acceptance_metrics_dropped, 0);
    ASSERT_EQ(executor.pending_accept_len_metrics_.size(), 1u);
    executor.pending_accept_len_metrics_.back().ready_event->synchronize();

    // The next round selects zero drafts and changes priority. Completed
    // A=6/B=2/G=10/V=6 must retain the previous round's budget and priorities.
    executor.dspark_verify_budget_   = 0;
    first->generateInput()->priority = 11;
    sampled.accept_len               = torch::tensor({1, 1}, torch::kInt32);
    MtpMetricsCollector zero_metrics;
    executor.collectDecodeMetrics(groups, ready, sampled, zero_metrics, 0, {}, {}, 0);
    EXPECT_EQ(zero_metrics.sp_engine_collector.verify_budget, 0);
    EXPECT_EQ(zero_metrics.sp_engine_collector.decided_draft_token_num, 0);
    EXPECT_EQ(zero_metrics.sp_engine_collector.total_accepted_token_num, 6);
    EXPECT_EQ(zero_metrics.sp_engine_collector.total_stream_num, 2);
    EXPECT_EQ(zero_metrics.sp_engine_collector.total_propose_token_num, 10);
    EXPECT_EQ(zero_metrics.sp_engine_collector.total_verify_draft_token_num, 6);
    EXPECT_EQ(zero_metrics.accepted_token_num_by_priority, (std::map<int32_t, int64_t>{{7, 4}, {9, 2}}));
    EXPECT_EQ(zero_metrics.sp_engine_collector.acceptance_metrics_dropped, 0);
    ASSERT_EQ(executor.pending_accept_len_metrics_.size(), 1u);
    EXPECT_EQ(executor.pending_accept_len_metrics_.back().total_verify_draft_token_num, 0);

    // A full-width plan uses the -1 sentinel. Metrics must translate that
    // sentinel to B*gamma=10.
    executor.dspark_verify_budget_ = 5;
    const auto full_width          = executor.prepareDSparkVerifyPlan(groups);
    ASSERT_EQ(full_width.draft_budget, -1);
    sampled.accept_len = torch::tensor({6, 6}, torch::kInt32);
    MtpMetricsCollector full_metrics;
    executor.collectDecodeMetrics(groups, ready, sampled, full_metrics, 0, {}, {}, full_width.draft_budget);
    EXPECT_EQ(full_metrics.sp_engine_collector.verify_budget, 5);
    EXPECT_EQ(full_metrics.sp_engine_collector.decided_draft_token_num, 10);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_accepted_token_num, 2);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_verify_draft_token_num, 0);

    // Aggregating another ready round adds A/B/G/V consistently without
    // changing the scheduler's not_skip decision or reporting a round twice.
    executor.collectPendingDecodeMetrics(full_metrics);
    EXPECT_FALSE(full_metrics.not_skip);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_accepted_token_num, 14);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_stream_num, 4);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_propose_token_num, 20);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_verify_draft_token_num, 10);
    EXPECT_EQ(full_metrics.sp_engine_collector.verify_budget, 5);
    EXPECT_EQ(full_metrics.sp_engine_collector.decided_draft_token_num, 10);
    EXPECT_EQ(full_metrics.accepted_token_num_by_priority, (std::map<int32_t, int64_t>{{9, 7}, {11, 7}}));
    executor.collectPendingDecodeMetrics(full_metrics);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_accepted_token_num, 14);
    EXPECT_EQ(full_metrics.sp_engine_collector.total_verify_draft_token_num, 10);
    EXPECT_TRUE(executor.pending_accept_len_metrics_.empty());

    executor.dspark_verify_budget_ = 1.1;
    executor.dspark_draft_rows_by_batch_ = {0, 2, 3};
    const auto          fractional = executor.prepareDSparkVerifyPlan(groups);
    sampled.accept_len = torch::tensor({2, 1}, torch::kInt32);
    MtpMetricsCollector fractional_metrics;
    executor.collectDecodeMetrics(groups, ready, sampled, fractional_metrics, 0, {}, {}, fractional.draft_budget);
    EXPECT_EQ(fractional_metrics.sp_engine_collector.decided_draft_token_num, 3);
    EXPECT_DOUBLE_EQ(fractional_metrics.sp_engine_collector.verify_budget, 1.5);
}

TEST_F(MtpExecutorTest, testAcceptLenMetricsQueueOwnsRowsAndRejectsOverflowWithoutOverwrite) {
    MtpExecutorTestConfig config;
    config.gen_num_per_cycle = 5;
    auto  components         = createMtpExecutorComponents(config);
    auto& executor           = *components.executor;
    auto  ready              = cuda_graph::makeGraphEvent();
    EXPECT_FALSE(executor.stageAcceptLenMetrics({}, ready, 2, {7, 9}, 6));
    EXPECT_FALSE(executor.consumePendingAcceptLenMetrics().valid);

    for (int round = 0; round < 8; ++round) {
        const int budget   = round % 6;
        auto      accepted = torch::tensor({int64_t(budget + 1), int64_t(1)}, torch::kInt64);
        ASSERT_TRUE(executor.stageAcceptLenMetrics(accepted, ready, 2, {7, 9}, 2 * budget));
        // Scheduler-owned host storage can be reused before the consumer.
        accepted.fill_(99);
    }
    ASSERT_EQ(executor.pending_accept_len_metrics_.size(), 8u);
    const auto* first_sum = executor.pending_accept_len_metrics_.front().accept_len_sum_cpu.data_ptr();
    const auto* last_rows = executor.pending_accept_len_metrics_.back().accept_len_rows_cpu.data_ptr();
    EXPECT_FALSE(executor.stageAcceptLenMetrics(torch::tensor({6, 6}, torch::kInt32), ready, 2, {1, 1}, 10));
    ASSERT_EQ(executor.pending_accept_len_metrics_.size(), 8u);
    EXPECT_EQ(executor.pending_accept_len_metrics_.front().accept_len_sum_cpu.data_ptr(), first_sum);
    EXPECT_EQ(executor.pending_accept_len_metrics_.back().accept_len_rows_cpu.data_ptr(), last_rows);

    const auto snapshot = executor.consumePendingAcceptLenMetrics();
    EXPECT_TRUE(snapshot.valid);
    EXPECT_EQ(snapshot.total_accept_len, 32);
    EXPECT_EQ(snapshot.total_stream_num, 16);
    EXPECT_EQ(snapshot.total_propose_token_num, 80);
    EXPECT_EQ(snapshot.total_verify_draft_token_num, 32);
    EXPECT_EQ(snapshot.accept_len_by_priority, (std::map<int32_t, int64_t>{{7, 24}, {9, 8}}));
    EXPECT_TRUE(executor.pending_accept_len_metrics_.empty());
    EXPECT_FALSE(executor.consumePendingAcceptLenMetrics().valid);

    // Capacity is reusable after draining, including the default full-width
    // budget used by non-DSpARK callers that omit the new optional argument.
    ASSERT_TRUE(executor.stageAcceptLenMetrics(torch::tensor({6, 6}, torch::kInt32), ready, 2, {}));
    const auto full = executor.consumePendingAcceptLenMetrics();
    EXPECT_EQ(full.total_accept_len, 12);
    EXPECT_EQ(full.total_verify_draft_token_num, 10);
    EXPECT_EQ(full.accept_len_by_priority, (std::map<int32_t, int64_t>{{0, 12}}));
}

#if USING_CUDA
TEST_F(MtpExecutorTest, DecodeEndpointSkipsFakeAndUnsampledRoundsBeforeWaitingOnTransfer) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        MtpExecutorTestConfig config;
        config.role_type = RoleType::DECODE;
        auto components = createMtpExecutorComponents(config);
        auto& executor = *components.executor;
        auto stream = createContextStream(components.model_config, components.runtime_config,
                                          components.resource_context, {0, 1});
        const auto unit = executor.cache_manager_->decodePublicationUnit();
        ASSERT_GT(unit, 0u);
        ASSERT_TRUE(stream->mayCrossDecodePublicationBoundary(unit, executor.propose_step_ + 1));
        for (int missing = 0; missing < 3; ++missing) {
            SCOPED_TRACE(missing);
            GptModelInputs target, draft;
            target.prefix_lengths = draft.prefix_lengths = torch::zeros({1}, torch::kInt32);
            target.input_lengths = draft.input_lengths = torch::ones({1}, torch::kInt32);
            target.kv_cache_block_id = torch::zeros({1, 1, 1}, torch::kInt32);
            target.is_fake_stream = missing == 0;
            draft.is_fake_stream = missing == 1;
            spec::SpeculativeSamplerOutput sampled;
            if (missing != 2) sampled.accept_len_cpu = torch::ones({1}, torch::kInt32);
            sampled.transfer_done_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            ScopedMetricsStreamGate gate(cuda_graph::toGraphStream(executor.collect_metrics_stream_));
            sampled.transfer_done_event->record(executor.collect_metrics_stream_);
            executor.retainDecodePublicationPages(StreamGroups({stream}), target, draft, sampled);
            EXPECT_FALSE(gate.timedOut()) << "idle/unsampled round waited for a transfer event";
            EXPECT_FALSE(sampled.transfer_done_event->query());
            EXPECT_FALSE(stream->latestDecodePublicationEndpoint());
            EXPECT_TRUE(stream->kvCache().decode_provisional_endpoints.empty());
            gate.release();
            sampled.transfer_done_event->synchronize();
        }
    });
}

TEST_F(MtpExecutorTest, PureFakeDecodeSkipsPublicationAdmissionAndStillDrainsOnError) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        runPackedDSparkDecodeCases({{true, 1}, {true, 1.25}});
        MtpExecutorTestConfig config;
        config.role_type                      = RoleType::DECODE;
        config.sp_type                        = SP_TYPE_DSPARK;
        config.dspark_mask_token_id           = 0;
        auto  components                      = createMtpExecutorComponents(config);
        auto& executor                        = *components.executor;
        auto  resources                       = components.resource_context;
        resources.cache_manager               = executor.cache_manager_;
        executor.v41_async_cache_reservation_ = true;
        auto* draft                           = components.fake_draft_model.get();
        draft->setSkipInputCheck(true);
        setupFakeModels(&executor,
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler),
                        std::move(components.fake_draft_prefill_model));

        for (bool mixed : {false, true}) {
            SCOPED_TRACE(mixed ? "mixed real and fake" : "pure fake");
            auto                         fake = MtpExecutor::createMinFakeDecodeStream(config.gen_num_per_cycle,
                                                               components.model_config,
                                                               components.runtime_config,
                                                               resources,
                                                               components.model_config.vocab_size,
                                                               true);
            std::list<GenerateStreamPtr> streams{fake};
            ASSERT_TRUE(fake->isActiveFakeDecodeStream());
            if (mixed) {
                streams.push_back(createDecodeStream(components.model_config,
                                                     components.runtime_config,
                                                     resources,
                                                     {0, 1},
                                                     {torch::tensor({{2}}, torch::kInt32), 1, -1, {}, {}}));
            }
            bool entered_forward = false;
            draft->setForwardObserver([&] {
                entered_forward = true;
                for (const auto& stream : streams) {
                    EXPECT_EQ(stream->async_bookkeeping_->submissions.load(), mixed ? 1u : 0u);
                }
                if (!mixed) {
                    // A failed preparer leaves completion unknown. Unwinding the
                    // fake round must still join it and retain its tensor owner.
                    executor.spec_logits_verify_async_runner_.launch(
                        [] { throw std::runtime_error("prepare failed"); });
                }
                throw std::runtime_error("proposal failed");
            });
            EXPECT_THROW(executor.process(streams), std::runtime_error);
            ASSERT_TRUE(entered_forward);
            EXPECT_NO_THROW(executor.spec_logits_verify_async_runner_.sync(cuda_graph::graphGetCurrentStream()));
            for (const auto& stream : streams) {
                EXPECT_EQ(stream->async_bookkeeping_->submissions.load(), 0u);
            }
            if (!mixed) {
                std::weak_ptr<GenerateStream> retained = fake;
                streams.clear();
                fake.reset();
                auto owner = retained.lock();
                ASSERT_TRUE(owner);
                EXPECT_EQ(owner->unknown_decode_publication_.get(), owner.get());
                EXPECT_FALSE(owner->isActiveFakeDecodeStream());
                MtpMetricsCollector metrics;
                EXPECT_TRUE(executor.decodeStep({owner}, metrics).ok());
                EXPECT_EQ(draft->forwardCount(), 1u);
                owner->unknown_decode_publication_.reset();  // The injected failure submitted no GPU writer.
            }
        }
    });
}

TEST_F(MtpExecutorTest, DecodeEndpointCapturePinsPendingPagesWithoutWaitingForFinalWriter) {
    autil::EnvGuard enabled("RTP_LLM_REMOTE_CACHE_ENABLE_DECODE_PUBLISH", "1");
    test::withDecodePublicationStartup([&] {
        MtpExecutorTestConfig config;
        config.role_type = RoleType::DECODE;
        config.sp_type = SP_TYPE_DSPARK;
        config.dspark_mask_token_id = 0;
        config.gen_num_per_cycle = 3;
        auto components = createMtpExecutorComponents(config);
        auto& executor = *components.executor;
        auto context = components.resource_context;
        context.cache_manager = executor.cache_manager_;
        auto stream = createContextStream(components.model_config, components.runtime_config, context, {0, 1, 2}, 16);
        ASSERT_TRUE(stream->initKVBlock().ok());
        const auto& tags = executor.cache_manager_->cacheConfig().groupTags();
        ASSERT_EQ(executor.cache_manager_->decodePublicationUnit(), 2u);
        ASSERT_TRUE(stream->mayCrossDecodePublicationBoundary(2, executor.propose_step_ + 1));
        size_t slots = 0;
        for (const auto& tag : tags) slots = std::max(slots, stream->kvCache().blocks(0, tag).size());
        ASSERT_GE(slots, 2u);
        GptModelInputs target, draft;
        target.kv_cache_group_tags = tags;
        target.prefix_lengths = draft.prefix_lengths = torch::tensor({2}, torch::kInt32);
        target.input_lengths = draft.input_lengths = torch::tensor({2}, torch::kInt32);
        target.kv_cache_block_id = torch::full(
            {static_cast<int64_t>(tags.size()), 1, static_cast<int64_t>(slots)}, NULL_BLOCK_IDX, torch::kInt32);
        for (size_t group = 0; group < tags.size(); ++group) {
            const auto& blocks = stream->kvCache().blocks(0, tags[group]);
            for (size_t slot = 0; slot < blocks.size(); ++slot)
                target.kv_cache_block_id.data_ptr<int32_t>()[group * slots + slot] = blocks[slot];
        }
        draft.last_hidden_states = torch::zeros({1, 1}, torch::kFloat32);
        spec::SpeculativeSamplerOutput sampled;
        sampled.accept_len_cpu = torch::tensor({2}, torch::kInt32);
        sampled.transfer_done_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        sampled.transfer_done_event->record(cuda_graph::graphGetCurrentStream());
        sampled.transfer_done_event->synchronize(); // Accept metadata is ready before the final-writer marker.
        ScopedMetricsStreamGate gate(cuda_graph::graphGetCurrentStream());
        auto final_writer = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
        final_writer->record(cuda_graph::graphGetCurrentStream());
        // This invokes the real production capture entry. The pre-optimization
        // first-capture sync drains the gated stream and trips its watchdog.
        executor.retainDecodePublicationPages(StreamGroups({stream}), target, draft, sampled);
        EXPECT_FALSE(gate.timedOut()) << "capture waited for the final writer instead of pinning pending pages";
        EXPECT_FALSE(final_writer->query());
        EXPECT_FALSE(stream->kvCache().decode_endpoint);
        const auto& candidates = stream->kvCache().decode_provisional_endpoints;
        ASSERT_EQ(candidates.size(), 1u);
        const auto& pending = candidates.front();
        ASSERT_TRUE(pending);
        EXPECT_EQ(pending->end, 4u);
        ASSERT_FALSE(pending->pages.empty());
        for (const auto& [tag, holds] : pending->pages) for (const auto& hold : holds) {
            ASSERT_TRUE(hold); EXPECT_TRUE(hold->pin); EXPECT_EQ(hold->pin.get(), hold->pool.get());
        }
        gate.release(); final_writer->synchronize();
        // A stream marker verifies host-wait placement and exact pins, not model
        // kernel write ranges, STATE contents, or an end-to-end speedup.
    });
}

TEST_F(MtpExecutorTest, testAcceptLenMetricsConsumeReadyPrefixWithoutWaitingOrSkippingPendingGpuRound) {
    MtpExecutorTestConfig config;
    config.gen_num_per_cycle = 5;
    auto  components         = createMtpExecutorComponents(config);
    auto& executor           = *components.executor;
    auto  ready              = cuda_graph::makeGraphEvent();
    ASSERT_TRUE(executor.stageAcceptLenMetrics(torch::tensor({1, 2}, torch::kInt32), ready, 2, {1, 2}, 2));
    auto gpu_accepted = torch::tensor({4, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    ready.record(cuda_graph::graphGetCurrentStream());
    ASSERT_TRUE(executor.stageAcceptLenMetrics(gpu_accepted, ready, 2, {7, 9}, 6));
    auto pending_ready = executor.pending_accept_len_metrics_.back().ready_event;
    ASSERT_TRUE(pending_ready);
    pending_ready->synchronize();
    ASSERT_TRUE(executor.stageAcceptLenMetrics(torch::tensor({1, 1}, torch::kInt32), ready, 2, {4}, 0));

    // Finish all allocations and real D2H staging before holding the stream.
    // Re-record its completion event after the gate: consume must treat the
    // round as pending even though its pinned memory already contains values.
    ScopedMetricsStreamGate gate(cuda_graph::toGraphStream(executor.collect_metrics_stream_));
    pending_ready->record(executor.collect_metrics_stream_);
    EXPECT_FALSE(pending_ready->query());
    const auto prefix = executor.consumePendingAcceptLenMetrics();
    EXPECT_TRUE(prefix.valid);
    EXPECT_EQ(prefix.total_accept_len, 3);
    EXPECT_EQ(prefix.total_stream_num, 2);
    EXPECT_EQ(prefix.total_propose_token_num, 10);
    EXPECT_EQ(prefix.total_verify_draft_token_num, 2);
    EXPECT_EQ(prefix.accept_len_by_priority, (std::map<int32_t, int64_t>{{1, 1}, {2, 2}}));
    EXPECT_EQ(executor.pending_accept_len_metrics_.size(), 2u);
    EXPECT_FALSE(executor.consumePendingAcceptLenMetrics().valid);
    EXPECT_FALSE(pending_ready->query());
    EXPECT_FALSE(gate.timedOut()) << "metrics consume waited for GPU completion";
    gate.release();
    pending_ready->synchronize();

    MtpMetricsCollector idle_metrics;
    executor.collectPendingDecodeMetrics(idle_metrics);
    EXPECT_FALSE(idle_metrics.not_skip);
    EXPECT_EQ(idle_metrics.sp_engine_collector.total_accepted_token_num, 8);
    EXPECT_EQ(idle_metrics.sp_engine_collector.total_stream_num, 4);
    EXPECT_EQ(idle_metrics.sp_engine_collector.total_propose_token_num, 20);
    EXPECT_EQ(idle_metrics.sp_engine_collector.total_verify_draft_token_num, 6);
    EXPECT_EQ(idle_metrics.sp_engine_collector.verify_budget, -1);
    EXPECT_EQ(idle_metrics.sp_engine_collector.decided_draft_token_num, -1);
    EXPECT_EQ(idle_metrics.accepted_token_num_by_priority, (std::map<int32_t, int64_t>{{4, 2}, {7, 4}, {9, 2}}));
    EXPECT_TRUE(executor.pending_accept_len_metrics_.empty());
}

TEST_F(MtpExecutorTest, testDecodeMetricsDroppedSampleDoesNotReplaceQueuedConfidenceOrBudget) {
    MtpExecutorTestConfig config;
    config.gen_num_per_cycle = 5;
    auto  components         = createMtpExecutorComponents(config);
    auto& executor           = *components.executor;
    auto  first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    StreamGroups groups({first, second});
    const auto   gpu_i32    = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto         accepted   = torch::tensor({2, 1}, gpu_i32);
    auto         confidence = torch::full({2, 5}, 0.9f, gpu_i32.dtype(torch::kFloat32));
    auto         lengths    = torch::tensor({3, 3}, gpu_i32);
    auto         ready      = cuda_graph::makeGraphEvent();
    ready.record(cuda_graph::graphGetCurrentStream());
    for (int round = 0; round < 8; ++round) {
        ASSERT_TRUE(executor.stageAcceptLenMetrics(accepted, ready, 2, {7, 9}, 2));
    }
    executor.pending_accept_len_metrics_.back().ready_event->synchronize();
    auto                    pending_ready = executor.pending_accept_len_metrics_.front().ready_event;
    const auto*             last_rows     = executor.pending_accept_len_metrics_.back().accept_len_rows_cpu.data_ptr();
    ScopedMetricsStreamGate gate(cuda_graph::toGraphStream(executor.collect_metrics_stream_));
    pending_ready->record(executor.collect_metrics_stream_);

    spec::SpeculativeSamplerOutput sampled;
    sampled.accept_len = accepted;
    MtpMetricsCollector dropped;
    executor.collectDecodeMetrics(groups, ready, sampled, dropped, 0, confidence, lengths, 6);
    EXPECT_FALSE(gate.timedOut());
    EXPECT_FALSE(pending_ready->query());
    EXPECT_EQ(dropped.sp_engine_collector.acceptance_metrics_dropped, 1);
    EXPECT_EQ(dropped.sp_engine_collector.verify_budget, 3);
    EXPECT_EQ(dropped.sp_engine_collector.decided_draft_token_num, 6);
    EXPECT_EQ(dropped.sp_engine_collector.total_accepted_token_num, 0);
    ASSERT_EQ(executor.pending_accept_len_metrics_.size(), 8u);
    EXPECT_EQ(executor.pending_accept_len_metrics_.back().accept_len_rows_cpu.data_ptr(), last_rows);
    EXPECT_FALSE(executor.pending_accept_len_metrics_.back().confidence_cpu.defined());
    EXPECT_FALSE(executor.pending_accept_len_metrics_.back().confidence_lengths_cpu.defined());
    EXPECT_EQ(executor.pending_accept_len_metrics_.back().total_verify_draft_token_num, 2);
    gate.release();
    pending_ready->synchronize();

    executor.collectPendingDecodeMetrics(dropped);
    EXPECT_EQ(dropped.sp_engine_collector.total_accepted_token_num, 24);
    EXPECT_EQ(dropped.sp_engine_collector.total_stream_num, 16);
    EXPECT_EQ(dropped.sp_engine_collector.total_propose_token_num, 80);
    EXPECT_EQ(dropped.sp_engine_collector.total_verify_draft_token_num, 16);
    EXPECT_EQ(dropped.accepted_token_num_by_priority, (std::map<int32_t, int64_t>{{7, 16}, {9, 8}}));
    EXPECT_EQ(dropped.sp_engine_collector.acceptance_metrics_dropped, 1);
    sampled.accept_len = torch::tensor({1, 1}, torch::kInt32);
    MtpMetricsCollector recovered;
    executor.collectDecodeMetrics(groups, ready, sampled, recovered, 0, {}, {}, 0);
    EXPECT_EQ(recovered.sp_engine_collector.acceptance_metrics_dropped, 0);
    EXPECT_EQ(recovered.sp_engine_collector.total_accepted_token_num, 0);
    EXPECT_EQ(recovered.sp_engine_collector.verify_budget, 0);
}

TEST_F(MtpExecutorTest, testDSparkNgramTailMetricsUseCompletedEligibleRows) {
    MtpExecutorTestConfig config;
    config.sp_type                          = SP_TYPE_DSPARK;
    config.role_type                        = RoleType::DECODE;
    config.gen_num_per_cycle                = 5;
    config.dspark_mask_token_id             = 0;
    config.dspark_ngram_width               = 8;
    config.packed_dspark_budget             = 5;
    config.dspark_draft_rows_by_batch       = {0, 5, 10, 15, 20};
    config.max_seq_len                      = 64;
    auto                         components = createMtpExecutorComponents(config);
    auto&                        executor   = *components.executor;
    std::list<GenerateStreamPtr> streams;
    for (int i = 0; i < 4; ++i) {
        streams.push_back(createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1}));
    }
    streams.back()->generateConfig()->force_sp_accept = true;
    StreamGroups        groups(streams);
    MtpMetricsCollector totals;
    const auto          i32     = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
    const auto          rates   = torch::ones({4, 8}, i32.dtype(torch::kFloat32));
    auto                collect = [&](const torch::Tensor& lengths, const torch::Tensor& accepted) {
        spec::SpeculativeSamplerOutput sampled;
        sampled.accept_len = accepted;
        auto ready         = cuda_graph::makeGraphEvent();
        ready.record(cuda_graph::graphGetCurrentStream());
        executor.collectDecodeMetrics(groups, ready, sampled, totals, 0, rates, lengths, 20);
        ASSERT_FALSE(executor.pending_accept_len_metrics_.empty());
        executor.pending_accept_len_metrics_.back().ready_event->synchronize();
        executor.collectPendingDecodeMetrics(totals);
    };
    // Row 0 accepts the first tail and rejects the next. Row 1 accepts its only tail.
    // The forced row would contribute another accepted tail if it leaked into calibration.
    collect(torch::tensor({8, 6, 0, 6}, i32), torch::tensor({7, 7, 1, 7}, i32));
    ASSERT_TRUE(totals.sp_engine_collector.ngram_tail_tokens);
    const auto& counts = *totals.sp_engine_collector.ngram_tail_tokens;
    EXPECT_EQ(counts.selected, 4);
    EXPECT_EQ(counts.attempted, 3);
    EXPECT_EQ(counts.accepted, 2);
    // Row 0 rejects before the tail. Row 1 reaches its first tail and rejects it.
    collect(torch::tensor({7, 7, 0, 6}, i32), torch::tensor({1, 6, 1, 7}, i32));
    EXPECT_EQ(counts.selected, 8);
    EXPECT_EQ(counts.attempted, 4);
    EXPECT_EQ(counts.accepted, 2);
}
#endif

TEST_F(MtpExecutorTest, testDSparkConfidenceMetricsOwnGrammarCapAcrossRounds) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DSPARK;
    config.dspark_mask_token_id = 0;
    auto       components       = createMtpExecutorComponents(config);
    const auto cuda_i32         = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    first->generateConfig()->force_sp_accept  = true;
    second->generateConfig()->force_sp_accept = true;
    StreamGroups groups({first, second});
    auto         rates =
        torch::full({2, static_cast<int64_t>(config.gen_num_per_cycle)}, 0.5f, cuda_i32.dtype(torch::kFloat32));
    spec::SpeculativeSamplerOutput sampled;
    sampled.accept_len = torch::tensor({2, 1}, cuda_i32);
    for (bool device_cap : {false, true}) {
        for (bool bounded : {false, true}) {
            SCOPED_TRACE(device_cap);
            SCOPED_TRACE(bounded);
            SpecLogitsVerifyRunner::LaunchResult result;
            auto cap = torch::tensor({1, 2}, device_cap ? cuda_i32 : cuda_i32.device(torch::kCPU));
            if (device_cap) {
                result.spec_cap_gpu = cap;
            } else {
                result.spec_cap_cpu = cap;
            }
            result.ready_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            result.ready_event->record(cuda_graph::graphGetCurrentStream());
            result.consumed_event = std::make_shared<torch::Event>(cuda_graph::makeGraphEvent());
            auto ready            = cuda_graph::makeGraphEvent();
            auto draft_lengths    = bounded ? torch::tensor({2, 0}, cuda_i32) : torch::Tensor();
            auto snapshot         = components.executor->snapshotConfidenceValidLengths(
                draft_lengths, result, c10::Device(torch::kCUDA), ready);
            // Match the verifier's next-round wait, then reuse its storage
            // before the delayed metrics consumer reads this round's result.
            result.consumed_event->synchronize();
            cap.fill_(0);
            ready.synchronize();
            EXPECT_TRUE(torch::equal(snapshot.cpu(), torch::tensor({1, bounded ? 0 : 2}, torch::kInt32)));
            MtpMetricsCollector collector;
            components.executor->collectDecodeMetrics(groups, ready, sampled, collector, 0, rates, snapshot);
            ASSERT_FALSE(components.executor->pending_accept_len_metrics_.empty());
            const auto& metrics = components.executor->pending_accept_len_metrics_.back();
            metrics.ready_event->synchronize();
            EXPECT_TRUE(
                torch::equal(metrics.confidence_lengths_cpu, torch::tensor({1, bounded ? 0 : 2}, torch::kInt32)));
            // Forced acceptance is deliberately excluded from calibration labels.
            EXPECT_TRUE(metrics.confidence_cpu.eq(0).all().item<bool>());
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkBoundedPlanUsesStableIdentitiesAndKeepsSeededBatchesBounded) {
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DSPARK;
    config.dspark_mask_token_id = 0;
    config.gen_num_per_cycle    = 3;
    auto  components            = createMtpExecutorComponents(config);
    auto& executor              = *components.executor;
    auto  first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    first->generateInput()->request_id  = 30;
    second->generateInput()->request_id = 10;
    StreamGroups groups({first, second});
    executor.dspark_confidence_mode_ = "bounded";
    executor.dspark_verify_budget_   = 1;
    const auto plan                  = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_EQ(plan.draft_budget, 2);
    EXPECT_EQ(plan.stable_order, (std::vector<int64_t>{1, 0}));
    const auto reordered = executor.prepareDSparkVerifyPlan(StreamGroups({second, first}));
    EXPECT_EQ(reordered.draft_budget, 2);
    EXPECT_EQ(reordered.stable_order, (std::vector<int64_t>{0, 1}));
    // All-zero ties must follow identity and then position, even after a row reorder.
    auto rates = torch::zeros({2, 3}, torch::kFloat32);
    auto lengths =
        spec::SpeculativeSampler::buildValidDraftLengths(rates, torch::tensor(plan.stable_order), plan.draft_budget);
    EXPECT_TRUE(torch::equal(lengths, torch::tensor({0, 2}, torch::kInt32)));
    auto reordered_lengths = spec::SpeculativeSampler::buildValidDraftLengths(
        rates, torch::tensor(reordered.stable_order), reordered.draft_budget);
    EXPECT_TRUE(torch::equal(reordered_lengths, lengths.flip(0)));
    second->generateInput()->request_id = 30;
    EXPECT_ANY_THROW(executor.prepareDSparkVerifyPlan(groups));
    second->generateInput()->request_id = 10;
    // A seed pins sampling, not the verification width: the seeded stream keeps
    // the same bounded budget as the rest of its batch.
    second->generateConfig()->random_seed = 7;
    EXPECT_EQ(executor.prepareDSparkVerifyPlan(groups).draft_budget, 2);
    executor.dspark_verify_budget_ = 1.1;
    executor.dspark_draft_rows_by_batch_ = {0, 2, 3};
    const auto fractional          = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_EQ(fractional.draft_budget, 3);  // ceil(2 * 1.1) for the whole batch.
    EXPECT_DOUBLE_EQ(fractional.budget_per_request, 1.1);
    second->generateConfig()->random_seed.reset();
    executor.dspark_draft_rows_by_batch_.clear();
    executor.dspark_verify_budget_ = 0;
    EXPECT_EQ(executor.prepareDSparkVerifyPlan(groups).draft_budget, 0);
    for (int64_t budget : {-1, 3}) {
        executor.dspark_verify_budget_ = budget;
        EXPECT_EQ(executor.prepareDSparkVerifyPlan(groups).draft_budget, -1);
    }
    executor.dspark_verify_budget_ = 1;
    for (const auto* mode : {"off", "observe"}) {
        executor.dspark_confidence_mode_ = mode;
        EXPECT_EQ(executor.prepareDSparkVerifyPlan(groups).draft_budget, -1);
    }
}

TEST_F(MtpExecutorTest, testDSparkCapacityPlanFreezesActualTargetAndCommitBeforeProposal) {
    class CapacityModel: public FakeModel {
    public:
        std::optional<DSparkCapturedCapacity> capacity;
        std::optional<DSparkCapturedCapacity> capturedDSparkCapacity(int64_t batch) const override {
            return capacity && batch <= capacity->graph_batch ? capacity : std::nullopt;
        }
    };
    MtpExecutorTestConfig config;
    config.sp_type                   = SP_TYPE_DSPARK;
    config.dspark_mask_token_id      = 0;
    config.gen_num_per_cycle         = 5;
    auto  components                 = createMtpExecutorComponents(config);
    auto& executor                   = *components.executor;
    executor.dspark_confidence_mode_ = "bounded";
    executor.dspark_verify_budget_   = 3;
    executor.dspark_packed_verify_   = true;
    auto  target                     = std::make_unique<CapacityModel>();
    auto  commit                     = std::make_unique<CapacityModel>();
    auto* target_ptr                 = target.get();
    auto* commit_ptr                 = commit.get();
    executor.setTargetModel(std::move(target));
    executor.setDraftPrefillModel(std::move(commit));
    std::vector<GenerateStreamPtr> streams;
    for (int row = 0; row < 9; ++row) {
        auto stream = createContextStream(
            components.model_config, components.runtime_config, components.resource_context, {0, 1});
        stream->generateInput()->request_id = 100 - row;
        streams.push_back(stream);
    }
    for (int batch : {3, 5, 9, 4}) {
        const int64_t graph_batch = batch <= 4 ? 4 : batch <= 8 ? 8 : 16;
        target_ptr->capacity      = DSparkCapturedCapacity{graph_batch, graph_batch * 4, 3};
        commit_ptr->capacity      = target_ptr->capacity;
        auto plan                 = executor.prepareDSparkVerifyPlan(
            StreamGroups(std::list<GenerateStreamPtr>(streams.begin(), streams.begin() + batch)));
        ASSERT_TRUE(plan.capacity);
        EXPECT_EQ(plan.capacity->graph.graph_batch, graph_batch);
        EXPECT_EQ(plan.capacity->query_rows, std::min<int64_t>(graph_batch * 4, batch * 6));
        EXPECT_EQ(plan.draft_budget, plan.capacity->query_rows - batch);
        EXPECT_EQ(plan.budget_per_request, 3);  // bank remains distinct from actual real V/B
        EXPECT_EQ(plan.stable_order.front(), batch - 1);
        auto frozen = plan;
        target_ptr->capacity.reset();
        commit_ptr->capacity.reset();
        EXPECT_EQ(frozen.draft_budget, plan.draft_budget);
        EXPECT_EQ(frozen.capacity->graph.graph_batch, graph_batch);
    }
    StreamGroups groups({streams[0], streams[1], streams[2]});
    executor.dspark_verify_budget_ = 3.4;
    executor.dspark_draft_rows_by_batch_ = {0, 4, 7, 11, 14};
    target_ptr->capacity           = DSparkCapturedCapacity{4, 18, 4, 14};
    commit_ptr->capacity           = target_ptr->capacity;
    auto fractional                = executor.prepareDSparkVerifyPlan(groups);
    ASSERT_TRUE(fractional.capacity);
    EXPECT_EQ(fractional.capacity->query_rows, 14);
    EXPECT_EQ(fractional.draft_budget, 11);
    executor.dspark_draft_rows_by_batch_.clear();
    executor.dspark_verify_budget_ = 3;
    target_ptr->capacity = DSparkCapturedCapacity{4, 16, 3};
    commit_ptr->capacity = DSparkCapturedCapacity{8, 32, 3};
    EXPECT_ANY_THROW(executor.prepareDSparkVerifyPlan(groups));
    commit_ptr->capacity.reset();
    EXPECT_ANY_THROW(executor.prepareDSparkVerifyPlan(groups));
    executor.sp_prefill_draft_model_.reset();
    EXPECT_ANY_THROW(executor.prepareDSparkVerifyPlan(groups));
    target_ptr->capacity.reset();
    auto legacy = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_FALSE(legacy.capacity);
    EXPECT_EQ(legacy.draft_budget, 9);  // graph-disabled/unavailable keeps existing policy
}

TEST_F(MtpExecutorTest, testDSparkAdaptivePlanUsesHistoricalConfidenceCostsAndSeededBatchesShareThePolicy) {
    constexpr int         gamma = 3;
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DSPARK;
    config.dspark_mask_token_id = 0;
    config.gen_num_per_cycle    = gamma;
    auto  components            = createMtpExecutorComponents(config);
    auto& executor              = *components.executor;
    auto  first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    first->generateInput()->request_id  = 30;
    second->generateInput()->request_id = 10;
    StreamGroups groups({first, second});
    executor.dspark_confidence_mode_          = "bounded";
    executor.dspark_verify_budget_            = 1;
    executor.dspark_packed_verify_            = true;
    executor.dspark_adaptive_budget_          = std::make_unique<spec::DSparkAdaptiveBudget>(gamma, 1);
    const std::array<double, gamma + 1> costs = {1.0, 1.5, 2.0, 3.0};
    for (int budget = 0; budget <= gamma; ++budget) {
        for (int sample = 0; sample < 5; ++sample) {
            executor.dspark_adaptive_budget_->observeCost(2, budget, costs[budget]);
        }
    }
    executor.dspark_adaptive_budget_->observeConfidence({30, 10}, {{1.f, 1.f, 1.f}, {1.f, 1.f, 1.f}});
    const auto high = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_EQ(high.budget_per_request, 2);
    EXPECT_EQ(high.draft_budget, 4);
    EXPECT_EQ(high.request_ids, (std::vector<int64_t>{30, 10}));
    EXPECT_EQ(high.stable_order, (std::vector<int64_t>{1, 0}));
    EXPECT_EQ(executor.dspark_verify_budget_, 1);

    executor.dspark_adaptive_budget_->observeConfidence({30, 10}, {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}});
    const auto low = executor.prepareDSparkVerifyPlan(StreamGroups({second, first}));
    EXPECT_EQ(low.budget_per_request, 0);
    EXPECT_EQ(low.draft_budget, 0);
    EXPECT_EQ(low.request_ids, (std::vector<int64_t>{10, 30}));
    EXPECT_EQ(low.stable_order, (std::vector<int64_t>{0, 1}));
    for (int sample = 0; sample < 5; ++sample) {
        executor.dspark_adaptive_budget_->observeCost(2, gamma, 0.5);
    }
    const auto cheap_full_width = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_EQ(cheap_full_width.budget_per_request, gamma);
    EXPECT_EQ(cheap_full_width.draft_budget, -1);

    // A seeded batch takes part in the adaptive policy. Acceptance draws are
    // keyed by (seed, absolute position), so a seed no longer has to freeze the
    // verification width, and the exploration cursor advances normally.
    executor.dspark_adaptive_budget_      = std::make_unique<spec::DSparkAdaptiveBudget>(gamma, 1);
    second->generateConfig()->random_seed = 7;
    const auto seeded                     = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_EQ(seeded.budget_per_request, 1);
    EXPECT_EQ(seeded.draft_budget, 2);
    EXPECT_FALSE(seeded.start_event);
    second->generateConfig()->random_seed.reset();
    // The seeded round consumed the first cold-start candidate, so the next
    // round explores the following one.
    const auto next_cold_start = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_EQ(next_cold_start.budget_per_request, 2);
    EXPECT_EQ(next_cold_start.draft_budget, 4);
}

TEST_F(MtpExecutorTest, testDSparkAdaptiveProposalReturnsFrozenChosenBudget) {
    constexpr int64_t     batch = 2, gamma = 3, vocab = 4;
    MtpExecutorTestConfig config;
    config.vocab_size           = vocab;
    config.vocab_size_override  = vocab;
    config.sp_type              = SP_TYPE_DSPARK;
    config.dspark_mask_token_id = 0;
    config.gen_num_per_cycle    = gamma;
    auto  components            = createMtpExecutorComponents(config);
    auto& executor              = *components.executor;
    auto  first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    first->generateInput()->request_id  = 20;
    second->generateInput()->request_id = 10;
    first->generateConfig()->do_sample  = false;
    second->generateConfig()->do_sample = false;
    StreamGroups groups({first, second});
    const auto   f32                          = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto   i32                          = f32.dtype(torch::kInt32);
    executor.dspark_confidence_mode_          = "bounded";
    executor.dspark_verify_budget_            = 1;
    executor.dspark_confidence_head_          = torch::zeros({1, 2}, f32);
    executor.dspark_packed_verify_            = true;
    executor.dspark_adaptive_budget_          = std::make_unique<spec::DSparkAdaptiveBudget>(gamma, 1);
    const std::array<double, gamma + 1> costs = {1.0, 1.5, 2.0, 3.0};
    for (int budget = 0; budget <= gamma; ++budget) {
        for (int sample = 0; sample < 5; ++sample) {
            executor.dspark_adaptive_budget_->observeCost(batch, budget, costs[budget]);
        }
    }
    executor.dspark_adaptive_budget_->observeConfidence({20, 10}, {{1.f, 1.f, 1.f}, {1.f, 1.f, 1.f}});
    GptModelOutputs proposal;
    proposal.logits = torch::tensor({0.f, 10.f, 0.f, 0.f}, f32).repeat({batch * gamma, 1});
    proposal.dspark_confidence_hidden_logits =
        torch::tensor({60.f, 60.f, 60.f, -60.f, -60.f, -60.f}, f32).reshape({batch * gamma, 1});
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->setOutputs({proposal});
    components.fake_draft_model->setForwardObserver([&executor]() {
        executor.dspark_adaptive_budget_->observeConfidence({20, 10}, {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}});
    });
    executor.setDraftModel(std::move(components.fake_draft_model));
    GptModelInputs input;
    input.combo_tokens   = torch::zeros({batch * gamma}, i32);
    input.input_lengths  = torch::full({batch}, gamma, i32);
    input.prefix_lengths = torch::full({batch}, 2, i32);
    DSparkRoundState round;
    round.anchors        = torch::tensor({1, 1}, i32);
    round.committed_ends = input.prefix_lengths;
    SamplerOutput draft;
    int64_t       forward_us = 0;
    const auto    chosen     = executor.runDSparkProposal(input, groups, round, draft, forward_us);
    EXPECT_EQ(chosen.budget_per_request, 2);
    EXPECT_EQ(chosen.draft_budget, 4);
    EXPECT_EQ(chosen.request_ids, (std::vector<int64_t>{20, 10}));
    EXPECT_EQ(chosen.stable_order, (std::vector<int64_t>{1, 0}));
    EXPECT_TRUE(chosen.start_event);
    EXPECT_FALSE(draft.valid_draft_lengths.defined());
    EXPECT_EQ(executor.dspark_verify_budget_, 1);
    // The update during proposal is visible only to the next round.
    const auto next = executor.prepareDSparkVerifyPlan(groups);
    EXPECT_EQ(next.budget_per_request, 0);
    EXPECT_EQ(next.draft_budget, 0);
    EXPECT_EQ(chosen.draft_budget, 4);
    // Length materialization is deferred until target preparation. Even after
    // the controller has selected zero for the next round, this round consumes
    // its frozen budget and identity order, rather than consulting it again.
    GptModelInputs target_input;
    const auto     layout = prepareDSparkBoundedTargetVerifyModelInput(executor.propose_step_,
                                                                   round,
                                                                   target_input,
                                                                   draft.token_ids,
                                                                   draft.confidence_rates,
                                                                   chosen.stable_order,
                                                                   chosen.draft_budget,
                                                                   executor.buffer_holder_,
                                                                   draft.valid_draft_lengths,
                                                                   &draft.token_ids);
    EXPECT_TRUE(torch::equal(draft.valid_draft_lengths.cpu(), torch::tensor({3, 1}, torch::kInt32)));
    EXPECT_EQ(draft.valid_draft_lengths.sum().item<int64_t>(), chosen.draft_budget);
    EXPECT_EQ(target_input.combo_tokens.numel(), batch + chosen.draft_budget);
    ASSERT_TRUE(layout.packed_to_dense.defined());
    EXPECT_EQ(layout.packed_to_dense.numel(), 6);
    EXPECT_TRUE(chosen.start_event);
}

TEST_F(MtpExecutorTest, testDSparkAdaptiveObservationUsesCudaEventsAndOwnsRequestIdentities) {
    constexpr int         gamma = 3;
    MtpExecutorTestConfig config;
    config.sp_type              = SP_TYPE_DSPARK;
    config.dspark_mask_token_id = 0;
    config.gen_num_per_cycle    = gamma;
    auto  components            = createMtpExecutorComponents(config);
    auto& executor              = *components.executor;
    auto  first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    first->generateInput()->request_id  = 30;
    second->generateInput()->request_id = 10;
    executor.dspark_confidence_mode_    = "bounded";
    executor.dspark_verify_budget_      = 1;
    executor.dspark_packed_verify_      = true;
    executor.dspark_adaptive_budget_    = std::make_unique<spec::DSparkAdaptiveBudget>(gamma, 1);
    auto plan                           = executor.prepareDSparkVerifyPlan(StreamGroups({first, second}));
    ASSERT_EQ(plan.budget_per_request, 1);
    const auto                          frozen            = plan;
    const std::array<double, gamma + 1> one_request_costs = {1.0, 1.5, 2.0, 3.0};
    for (int budget = 0; budget <= gamma; ++budget) {
        for (int sample = 0; sample < 5; ++sample) {
            executor.dspark_adaptive_budget_->observeCost(1, budget, one_request_costs[budget]);
            if (budget != 1) {
                executor.dspark_adaptive_budget_->observeCost(2, budget, 1000000.0);
            }
        }
    }
    plan.start_event = std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT);
    plan.start_event->record(cuda_graph::graphGetCurrentStream());
    auto rates = torch::ones({2, gamma}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    rates.select(0, 1).zero_();
    auto finish = std::make_shared<torch::Event>(GRAPH_DEVICE_TYPE, c10::EventFlag::BACKEND_DEFAULT);
    finish->record(cuda_graph::graphGetCurrentStream());
    for (int sample = 0; sample < 5; ++sample) {
        executor.stageDSparkBudgetObservation(plan, rates, finish);
    }
    ASSERT_EQ(executor.dspark_budget_observations_.size(), 5u);
    EXPECT_TRUE(executor.dspark_budget_observations_.front().confidence_cpu.is_pinned());
    EXPECT_EQ(executor.dspark_budget_observations_.front().request_ids, (std::vector<int64_t>{30, 10}));
    // Scheduler metadata and the caller's plan can change while D2H is pending.
    // The observation must retain both identities and the measured budget.
    first->generateInput()->request_id  = 99;
    second->generateInput()->request_id = 98;
    plan.request_ids                    = {99, 98};
    plan.budget_per_request             = 0;
    executor.dspark_budget_observations_.back().ready_event->synchronize();
    const double measured_ms = plan.start_event->elapsedTime(*finish);
    ASSERT_GT(measured_ms, 0.0);
    rates.zero_();
    executor.consumeDSparkBudgetObservations();
    EXPECT_TRUE(executor.dspark_budget_observations_.empty());
    const auto learned = executor.dspark_adaptive_budget_->choose({10, 30});
    EXPECT_EQ(learned.budget_per_request, 1);
    EXPECT_NEAR(learned.estimated_ms, measured_ms, 1e-5);

    // Query independent policy snapshots because choose() retires inactive IDs.
    // If row order had replaced request identity, these decisions would swap.
    auto high_history = *executor.dspark_adaptive_budget_;
    auto low_history  = *executor.dspark_adaptive_budget_;
    EXPECT_EQ(high_history.choose({30}).budget_per_request, 2);
    EXPECT_EQ(low_history.choose({10}).budget_per_request, 0);
    EXPECT_EQ(frozen.request_ids, (std::vector<int64_t>{30, 10}));
    EXPECT_EQ(frozen.budget_per_request, 1);
    EXPECT_EQ(frozen.draft_budget, 2);
}

TEST_F(MtpExecutorTest, testDSparkBoundedProposalFreezesBudgetAndAdvancesTwoRounds) {
    constexpr int64_t     batch = 2, gamma = 3, vocab = 4;
    MtpExecutorTestConfig config;
    config.vocab_size           = vocab;
    config.vocab_size_override  = vocab;
    config.sp_type              = SP_TYPE_DSPARK;
    config.dspark_mask_token_id = 0;
    config.gen_num_per_cycle    = gamma;
    auto  components            = createMtpExecutorComponents(config);
    auto& executor              = *components.executor;
    auto  first =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto second =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    first->generateInput()->request_id  = 20;
    second->generateInput()->request_id = 10;
    first->generateConfig()->do_sample  = false;
    second->generateConfig()->do_sample = false;
    StreamGroups groups({first, second});
    const auto   f32                 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto   i32                 = f32.dtype(torch::kInt32);
    executor.dspark_confidence_mode_ = "bounded";
    executor.dspark_verify_budget_   = 1;
    executor.dspark_confidence_head_ = torch::zeros({1, 2}, f32);
    GptModelOutputs proposal;
    proposal.logits = torch::tensor({0.f, 10.f, 0.f, 0.f}, f32).repeat({batch * gamma, 1});
    proposal.dspark_confidence_hidden_logits =
        torch::tensor({60.f, 60.f, 60.f, -60.f, -60.f, -60.f}, f32).reshape({batch * gamma, 1});
    components.fake_draft_model->setSkipInputCheck(true);
    components.fake_draft_model->setOutputs({proposal, proposal});
    // A change during forward is too late to change this round's frozen K.
    components.fake_draft_model->setForwardObserver([&executor]() { executor.dspark_verify_budget_ = 0; });
    executor.setDraftModel(std::move(components.fake_draft_model));
    GptModelInputs input;
    input.combo_tokens   = torch::zeros({batch * gamma}, i32);
    input.input_lengths  = torch::full({batch}, gamma, i32);
    input.prefix_lengths = torch::full({batch}, 2, i32);
    DSparkRoundState round;
    round.anchors = torch::tensor({1, 1}, i32);
    SamplerOutput draft;
    int64_t       forward_us = 0;
    executor.runDSparkProposal(input, groups, round, draft, forward_us);
    EXPECT_TRUE(torch::equal(draft.valid_draft_lengths.cpu(), torch::tensor({2, 0}, torch::kInt32)));
    EXPECT_TRUE(draft.token_ids.eq(1).all().item<bool>());
    SamplerOutput target;
    target.token_ids                = torch::tensor({1, 1, 2, 3, 2, 3, 3, 3}, i32).reshape({batch * (gamma + 1), 1});
    target.token_ids_are_point_mass = true;
    target.all_probs                = torch::empty({batch, gamma + 1, vocab}, f32);
    spec::SpeculativeSampler verifier(torch::Tensor(), gamma);
    auto                     verified = verifier.forward({first, second}, draft, target);
    EXPECT_TRUE(torch::equal(verified.accept_len.cpu(), torch::tensor({3, 1}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(verified.accept_tokens.cpu(), torch::tensor({{1, 1, 2, 0}, {2, 0, 0, 0}}, torch::kInt32)));
    auto positions      = torch::tensor({10, 11, 12, 13, 20, 21, 22, 23}, i32);
    auto next_positions = MtpExecutor::advanceDSparkPositionIds(positions, verified.accept_len, batch, gamma + 1);
    EXPECT_TRUE(torch::equal(next_positions.cpu().reshape({-1}), torch::tensor({13, 21}, torch::kInt32)));
    round.anchors =
        verified.accept_tokens.gather(1, (verified.accept_len.to(torch::kInt64) - 1).unsqueeze(1)).reshape({batch});
    EXPECT_TRUE(torch::equal(round.anchors.cpu(), torch::tensor({2, 2}, torch::kInt32)));
    // Round two sees K=0. The physical target stride stays gamma+1 but only
    // row zero supplies the next token, regardless of the drafted suffix.
    executor.runDSparkProposal(input, groups, round, draft, forward_us);
    EXPECT_TRUE(draft.valid_draft_lengths.eq(0).all().item<bool>());
    target.token_ids  = torch::tensor({3, 2, 2, 2, 0, 3, 3, 3}, i32).reshape({batch * (gamma + 1), 1});
    auto second_round = verifier.forward({first, second}, draft, target);
    EXPECT_TRUE(torch::equal(second_round.accept_len.cpu(), torch::tensor({1, 1}, torch::kInt32)));
    EXPECT_TRUE(
        torch::equal(second_round.accept_tokens.cpu(), torch::tensor({{3, 0, 0, 0}, {0, 0, 0, 0}}, torch::kInt32)));
    // Explicit full width preserves the production sampler's outputs and RNG.
    auto full_draft                = draft;
    full_draft.valid_draft_lengths = torch::Tensor();
    torch::manual_seed(123);
    auto legacy                    = verifier.forward({first, second}, full_draft, target);
    auto legacy_rng_tail           = torch::rand({8}, f32);
    full_draft.valid_draft_lengths = torch::full({batch}, gamma, i32);
    torch::manual_seed(123);
    auto full = verifier.forward({first, second}, full_draft, target);
    EXPECT_TRUE(torch::equal(full.accept_len, legacy.accept_len));
    EXPECT_TRUE(torch::equal(full.accept_tokens, legacy.accept_tokens));
    EXPECT_TRUE(torch::equal(torch::rand({8}, f32), legacy_rng_tail));
}

TEST_F(MtpExecutorTest, testSpeculativeSamplerForceAcceptMaskPreservesUnforcedRows) {
    constexpr int32_t     gamma = 2, vocab_size = 4;
    MtpExecutorTestConfig test_config;
    test_config.vocab_size        = vocab_size;
    test_config.gen_num_per_cycle = gamma;
    auto components               = createMtpExecutorComponents(test_config);
    auto forced =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    auto normal =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    forced->generateConfig()->do_sample       = false;
    normal->generateConfig()->do_sample       = false;
    forced->generateConfig()->force_sp_accept = true;
    auto          cuda_int                    = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    SamplerOutput draft;
    draft.token_ids                = torch::tensor({1, 3, 1, 3}, cuda_int).reshape({2, gamma});
    draft.token_ids_are_point_mass = true;
    SamplerOutput target;
    target.token_ids = torch::full({2 * (gamma + 1), 2}, 99, cuda_int);
    target.token_ids.select(1, 1).copy_(torch::tensor({2, 2, 0, 2, 2, 0}, cuda_int));
    target.all_probs                = torch::empty({2, gamma + 1, vocab_size}, cuda_int.dtype(torch::kFloat32));
    target.token_ids_are_point_mass = true;
    spec::SpeculativeSampler verifier(torch::Tensor(), gamma);
    auto                     output = verifier.forward({forced, normal}, draft, target);
    EXPECT_TRUE(torch::equal(output.accept_len.cpu(), torch::tensor({3, 1}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(output.accept_tokens.cpu(), torch::tensor({{1, 3, 0}, {2, 0, 0}}, torch::kInt32)));
}

TEST_F(MtpExecutorTest, testDSparkDraftMixedBatchKeepsDenseQForStochasticRow) {
    constexpr int32_t gamma      = 3;
    constexpr int32_t vocab_size = 4;

    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab_size;
    test_config.gen_num_per_cycle    = gamma;
    test_config.vocab_size_override  = vocab_size;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);

    auto base_logits = torch::tensor({0.1f, 0.4f, 0.3f, 0.4f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.2f, 0.4f, 0.3f,
                                      0.2f, 0.5f, 0.1f, 0.4f, 0.3f, 0.1f, 0.2f, 0.6f, 0.4f, 0.2f, 0.5f, 0.1f})
                           .reshape({2, gamma, vocab_size})
                           .to(torch::kCUDA);
    auto anchors = torch::tensor({1, 2}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));

    auto greedy_stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    greedy_stream->generateConfig()->do_sample = false;
    auto stochastic_stream =
        createContextStream(components.model_config, components.runtime_config, components.resource_context, {0, 1});
    stochastic_stream->generateConfig()->do_sample   = true;
    stochastic_stream->generateConfig()->top_k       = 0;
    stochastic_stream->generateConfig()->temperature = 0.5f;
    StreamGroups stream_groups({greedy_stream, stochastic_stream});

    auto output =
        components.executor->sampleDSparkDraft(stream_groups, base_logits.reshape({2 * gamma, vocab_size}), anchors);
    // One stochastic row keeps the whole batch on the dense-q contract.
    EXPECT_FALSE(output.token_ids_are_point_mass);
    ASSERT_TRUE(output.all_probs.defined());
    EXPECT_EQ((std::vector<int64_t>{2, gamma, vocab_size}), output.all_probs.sizes().vec());
    // The greedy row retains the dense tiny-T distribution, including ties.
    EXPECT_TRUE(torch::allclose(output.all_probs.select(0, 0), torch::softmax(base_logits.select(0, 0) / 1.0e-6f, -1)));
    EXPECT_FLOAT_EQ(output.all_probs[0][0][1].item<float>(), 0.5f);
    EXPECT_FLOAT_EQ(output.all_probs[0][0][3].item<float>(), 0.5f);
    EXPECT_TRUE(output.all_probs.select(0, 0).isfinite().all().item<bool>());
    // Stochastic row 1 uses the request temperature.
    EXPECT_TRUE(torch::allclose(
        output.all_probs.select(0, 1), torch::softmax(base_logits.select(0, 1) / 0.5f, -1), 1e-5, 1e-6));
}

TEST_F(MtpExecutorTest, testDSparkForceTopKValidatesSupportedWidths) {
    {
        autil::EnvGuard restore_env("RTP_LLM_DSPARK_FORCE_TOPK", "4096");
        unsetenv("RTP_LLM_DSPARK_FORCE_TOPK");
        EXPECT_EQ(speculative::dsparkForceTopK(), 1024);
    }
    for (const auto* value : {"0", "512", "1024", "4096"}) {
        autil::EnvGuard force_topk("RTP_LLM_DSPARK_FORCE_TOPK", value);
        EXPECT_EQ(speculative::dsparkForceTopK(), std::stoi(value));
    }
    for (const auto* value : {"", "-1", "1", "513", "2048", "8192", "1024x", "999999999999999999999999"}) {
        autil::EnvGuard force_topk("RTP_LLM_DSPARK_FORCE_TOPK", value);
        EXPECT_ANY_THROW(speculative::dsparkForceTopK());
    }
}

TEST_F(MtpExecutorTest, testDSparkDraftPureExplicitTopKUsesFullAndMixedUsesCap) {
    autil::EnvGuard       target_cap("RTP_LLM_DSPARK_FORCE_TOPK", "4096");
    constexpr int         vocab = 8192;
    MtpExecutorTestConfig test_config;
    test_config.vocab_size           = vocab;
    test_config.vocab_size_override  = vocab;
    test_config.gen_num_per_cycle    = 1;
    test_config.sp_type              = SP_TYPE_DSPARK;
    test_config.dspark_mask_token_id = 0;
    auto components                  = createMtpExecutorComponents(test_config);
    auto floats                      = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto ints                        = floats.dtype(torch::kInt32);
    auto run                         = [&](auto& test_components,
                   int   test_vocab,
                   int   batch,
                   int   first_k,
                   int   other_k,
                   bool  other_do_sample = true,
                   float top_p           = 1.0f,
                   int   tied_logits     = 0) {
        std::list<GenerateStreamPtr> streams;
        for (int i = 0; i < batch; ++i) {
            auto stream = createContextStream(
                test_components.model_config, test_components.runtime_config, test_components.resource_context, {0, 1});
            stream->generateConfig()->do_sample = i == 0 || other_do_sample;
            stream->generateConfig()->top_k     = i == 0 ? first_k : other_k;
            stream->generateConfig()->top_p     = top_p;
            streams.push_back(stream);
        }
        auto logits = tied_logits ? torch::full({batch, test_vocab}, -std::numeric_limits<float>::infinity(), floats) :
                                                            torch::randn({batch, test_vocab}, floats);
        if (tied_logits) {
            logits.slice(1, 0, tied_logits).fill_(5.0f);
        }
        auto anchors = torch::zeros({batch}, ints);
        return test_components.executor->sampleDSparkDraft(StreamGroups(streams), logits, anchors);
    };
    for (const auto* cap : {"0", "512", "1024", "4096"}) {
        autil::EnvGuard force_topk("RTP_LLM_DSPARK_FORCE_TOPK", cap);
        const int       width = std::stoi(cap);
        for (float top_p : {0.0f, 0.95f, 1.0f}) {
            auto sampled = run(components, vocab, 16, 0, 0, true, top_p);
            EXPECT_EQ(sampled.all_probs.size(2), width ? width : vocab);
            EXPECT_EQ(sampled.all_probs_indices.defined(), width != 0);
            EXPECT_TRUE(sampled.all_probs.sum(-1).allclose(torch::ones({16, 1}, floats), 1e-4, 1e-4));
        }
    }
    auto small_pure = run(components, vocab, 16, 1024, 1024);
    EXPECT_EQ(small_pure.all_probs.size(2), vocab);
    EXPECT_FALSE(small_pure.all_probs_indices.defined());

    auto pure_no_k_p1 = run(components, vocab, 2, 0, 0);
    EXPECT_EQ(pure_no_k_p1.all_probs.size(2), 4096);
    EXPECT_TRUE(pure_no_k_p1.all_probs_indices.defined());

    auto pure_no_k_p95 = run(components, vocab, 2, 0, 0, true, 0.95f);
    EXPECT_EQ(pure_no_k_p95.all_probs.size(2), 4096);
    EXPECT_TRUE(pure_no_k_p95.all_probs_indices.defined());

    auto small_vocab_large_batch = run(components, vocab, 56, 1024, 1024);
    EXPECT_EQ(small_vocab_large_batch.all_probs.size(2), vocab);
    EXPECT_FALSE(small_vocab_large_batch.all_probs_indices.defined());

    auto mixed = run(components, vocab, 2, 8192, 40);
    EXPECT_EQ(mixed.all_probs.size(2), 4096);
    EXPECT_TRUE(mixed.all_probs_indices.defined());

    auto mixed_greedy = run(components, vocab, 2, 40, 40, false);
    EXPECT_EQ(mixed_greedy.all_probs.size(2), 4096);
    EXPECT_TRUE(mixed_greedy.all_probs_indices.defined());

    constexpr int large_vocab                    = 129280;
    test_config.vocab_size                       = large_vocab;
    test_config.vocab_size_override              = large_vocab;
    auto large_components                        = createMtpExecutorComponents(test_config);
    auto bf16                                    = floats.dtype(torch::kBFloat16);
    large_components.executor->dspark_markov_w1_ = torch::zeros({large_vocab, 1}, bf16);
    large_components.executor->dspark_markov_w2_ = torch::zeros({large_vocab, 1}, bf16);
    auto large_mixed                             = run(large_components, large_vocab, 2, 8192, 40);
    EXPECT_EQ(large_mixed.all_probs.size(2), 4096);
    EXPECT_TRUE(large_mixed.all_probs_indices.defined());
    auto large_mixed_topp = run(large_components, large_vocab, 2, 8192, 40, true, 0.95f);
    EXPECT_EQ(large_mixed_topp.all_probs.size(2), 4096);
    EXPECT_TRUE(large_mixed_topp.all_probs_indices.defined());
    EXPECT_TRUE(large_mixed_topp.all_probs_indices.ge(0).all().item<bool>());
    EXPECT_TRUE(large_mixed_topp.all_probs_indices.lt(large_vocab).all().item<bool>());
    auto bounded_mixed_topp = run(large_components, large_vocab, 2, 41, 40, true, 0.95f);
    EXPECT_EQ(bounded_mixed_topp.all_probs.size(2), 4096);
    ASSERT_TRUE(bounded_mixed_topp.all_probs_indices.defined());
    EXPECT_TRUE(bounded_mixed_topp.all_probs_indices.ge(0).all().item<bool>());
    EXPECT_TRUE(bounded_mixed_topp.all_probs_indices.lt(large_vocab).all().item<bool>());
    EXPECT_TRUE(bounded_mixed_topp.all_probs.sum(-1).allclose(torch::ones({2, 1}, floats), 1e-4, 1e-4));
    auto large_single = run(large_components, large_vocab, 1, 40, 40);
    EXPECT_EQ(large_single.all_probs.size(2), large_vocab);
    EXPECT_FALSE(large_single.all_probs_indices.defined());
    auto large_pure = run(large_components, large_vocab, 8, 40, 40);
    EXPECT_EQ(large_pure.all_probs.size(2), large_vocab);
    EXPECT_FALSE(large_pure.all_probs_indices.defined());
    auto large_pure_k1024 = run(large_components, large_vocab, 56, 1024, 1024);
    EXPECT_EQ(large_pure_k1024.all_probs.size(2), large_vocab);
    EXPECT_FALSE(large_pure_k1024.all_probs_indices.defined());

    auto large_joint = run(large_components, large_vocab, 8, 40, 40, true, 0.95f);
    EXPECT_EQ(large_joint.all_probs.size(2), large_vocab);
    EXPECT_FALSE(large_joint.all_probs_indices.defined());

    // Full top-k retains all equal-probability tokens across the old K4096
    // preselection boundary; compact preselection would drop 904 of these.
    auto tied = run(large_components, large_vocab, 8, 40, 40, true, 1.0f, 5000);
    EXPECT_EQ(tied.all_probs.size(2), large_vocab);
    EXPECT_FALSE(tied.all_probs_indices.defined());
    auto tied_q = tied.all_probs.select(1, 0);
    EXPECT_TRUE(torch::allclose(tied_q.slice(1, 0, 5000), torch::full({8, 5000}, 1.0f / 5000.0f, floats), 1e-4, 1e-7));
    EXPECT_TRUE(tied_q.slice(1, 5000).eq(0).all().item<bool>());
}

TEST_F(MtpExecutorTest, testDSparkDraftUsesSequentialMarkovDistributionWithTopP) {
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
        auto actual_q   = output.all_probs.select(1, step);
        auto sorted     = raw_probs.sort(-1, true);
        auto values     = std::get<0>(sorted);
        auto nucleus    = values.cumsum(-1).sub(values).lt(top_p);
        auto cutoff     = values.masked_fill(~nucleus, std::numeric_limits<float>::infinity()).amin(-1, true);
        auto keep       = values.ge(cutoff);
        auto expected_q = torch::zeros_like(raw_probs).scatter_(1, std::get<1>(sorted), values.masked_fill(~keep, 0.0));
        expected_q.div_(expected_q.sum(-1, true));
        EXPECT_TRUE(torch::allclose(actual_q, expected_q, 1e-5, 1e-6));
        EXPECT_EQ(actual_q.gt(0).sum().item<int64_t>(), expected_q.gt(0).sum().item<int64_t>());
        auto sampled_token = output.token_ids.select(1, step).to(torch::kLong);
        EXPECT_TRUE(actual_q.gather(1, sampled_token.unsqueeze(1)).gt(0).all().item<bool>());
        previous_tokens = std::move(sampled_token);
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

    auto output = sampler.sampleDSparkDraft(
        base_logits, anchors, temperature, {}, {}, markov_w1, markov_w2, draft_vocab_size, false);

    EXPECT_EQ((std::vector<int32_t>{5, 5}), toVec<int32_t>(output.token_ids.cpu()));
    auto expected_second_q = torch::softmax(torch::tensor({-100.0f, 0.0f, 100.0f}), -1);
    EXPECT_TRUE(torch::allclose(output.all_probs[0][1].cpu(), expected_second_q));

    // The all-greedy point-mass path runs the same d2t-mapped Markov chain
    // without materializing q: identical tokens, no all_probs.
    auto point_mass_output = sampler.sampleDSparkDraft(
        base_logits, anchors, temperature, {}, {}, markov_w1, markov_w2, draft_vocab_size, true);
    EXPECT_TRUE(point_mass_output.token_ids_are_point_mass);
    EXPECT_FALSE(point_mass_output.all_probs.defined());
    EXPECT_EQ((std::vector<int32_t>{5, 5}), toVec<int32_t>(point_mass_output.token_ids.cpu()));
}

TEST_F(MtpExecutorTest, testDSparkForceTopKMapsDraftDistributionToVocabulary) {
    namespace spec                 = rtp_llm::speculative;
    constexpr int32_t        gamma = 2, draft_vocab = 4, target_vocab = 8;
    auto                     d2t = torch::tensor({1, 3, 5, 7}, torch::kInt64).to(torch::kCUDA);
    spec::SpeculativeSampler sampler(d2t, gamma);
    auto                     logits = torch::tensor({0.0f, 4.0f, 1.0f, 3.0f, 5.0f, 0.0f, 4.0f, 1.0f}, torch::kFloat32)
                      .reshape({gamma, draft_vocab})
                      .to(torch::kCUDA);
    auto anchors     = torch::tensor({0}, torch::kInt32).to(torch::kCUDA);
    auto temperature = torch::ones({1}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto markov_w1   = torch::zeros({target_vocab, 1}, temperature.options());
    auto markov_w2   = torch::zeros({draft_vocab, 1}, temperature.options());
    auto output =
        sampler.sampleDSparkDraft(logits, anchors, temperature, {}, {}, markov_w1, markov_w2, draft_vocab, false, 2);
    auto q               = output.all_probs.cpu().contiguous();
    auto ids             = toVec<int32_t>(output.token_ids.cpu());
    auto expected_first  = torch::softmax(torch::tensor({4.0f, 3.0f}), -1);
    auto expected_second = torch::softmax(torch::tensor({5.0f, 4.0f}), -1);
    EXPECT_NEAR(q[0][0][1].item<float>(), expected_first[0].item<float>(), 1e-5f);
    EXPECT_NEAR(q[0][0][3].item<float>(), expected_first[1].item<float>(), 1e-5f);
    EXPECT_NEAR(q[0][1][0].item<float>(), expected_second[0].item<float>(), 1e-5f);
    EXPECT_NEAR(q[0][1][2].item<float>(), expected_second[1].item<float>(), 1e-5f);
    EXPECT_EQ(q[0][0][0].item<float>(), 0.0f);
    EXPECT_EQ(q[0][0][2].item<float>(), 0.0f);
    EXPECT_EQ(q[0][1][1].item<float>(), 0.0f);
    EXPECT_EQ(q[0][1][3].item<float>(), 0.0f);
    EXPECT_TRUE(ids[0] == 3 || ids[0] == 7);
    EXPECT_TRUE(ids[1] == 1 || ids[1] == 5);
}

#if USING_CUDA
TEST_F(MtpExecutorTest, testDSparkForceTopK4096PreservesFullVocabularyQ) {
    const auto* properties = at::cuda::getDeviceProperties(0);
    if (properties->major != 10 || (properties->minor != 0 && properties->minor != 3)) {
        GTEST_SKIP() << "DeepSelect FP32 K4096 requires SM100 or SM103";
    }
    constexpr int64_t  batch = 2, vocab = 8192;
    std::vector<float> values(batch * vocab, -30.0f);
    values[7]                            = 3.0f;
    values[111]                          = 3.0f;
    values[4097]                         = 2.0f;
    values[vocab]                        = 5.0f;
    values[vocab + 1]                    = 4.0f;
    values[vocab + 2]                    = 3.0f;
    auto                     f32         = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     logits      = torch::tensor(values).reshape({batch, vocab}).to(torch::kCUDA);
    auto                     anchors     = torch::zeros({batch}, f32.dtype(torch::kInt32));
    auto                     temperature = torch::tensor({1.0f, 2.0f}, torch::kFloat32).to(torch::kCUDA);
    auto                     top_p       = torch::full({batch}, 0.75f, f32);
    auto                     markov      = torch::zeros({vocab, 1}, f32.dtype(torch::kBFloat16));
    spec::SpeculativeSampler sampler(torch::Tensor(), 1);

    std::vector<float> expected_values(batch * vocab, 0.0f);
    expected_values[7] = expected_values[111] = 0.5f;
    expected_values[vocab]                    = 0.62245933f;
    expected_values[vocab + 1]                = 0.37754067f;
    auto expected                             = torch::tensor(expected_values).reshape({batch, vocab}).to(torch::kCUDA);
    auto output =
        sampler.sampleDSparkDraft(logits, anchors, temperature, {}, top_p, markov, markov, vocab, false, 4096);
    ASSERT_TRUE(output.all_probs_indices.defined());
    EXPECT_EQ(output.all_probs.size(2), 4096);
    auto dense_q = torch::zeros_like(expected).scatter_(
        1, output.all_probs_indices.select(1, 0).to(torch::kLong), output.all_probs.select(1, 0));
    EXPECT_TRUE(torch::allclose(dense_q, expected, 1e-5, 1e-6));
    auto tokens = toVec<int32_t>(output.token_ids.cpu());
    EXPECT_TRUE(tokens[0] == 7 || tokens[0] == 111);
    EXPECT_TRUE(tokens[1] == 0 || tokens[1] == 1);

    auto top_k = torch::full({batch}, 2, f32.dtype(torch::kInt32));
    auto explicit_k =
        sampler.sampleDSparkDraft(logits, anchors, temperature, top_k, top_p, markov, markov, vocab, false, 4096);
    ASSERT_TRUE(explicit_k.all_probs_indices.defined());
    auto explicit_dense_q = torch::zeros_like(expected).scatter_(
        1, explicit_k.all_probs_indices.select(1, 0).to(torch::kLong), explicit_k.all_probs.select(1, 0));
    EXPECT_TRUE(torch::allclose(explicit_dense_q, expected, 1e-5, 1e-6));
}
TEST_F(MtpExecutorTest, testDSparkForceTopK4096SparseDraftQ) {
    const auto* properties = at::cuda::getDeviceProperties(0);
    if (properties->major != 10 || (properties->minor != 0 && properties->minor != 3)) {
        GTEST_SKIP() << "DeepSelect FP32 K4096 requires SM100 or SM103";
    }
    constexpr int64_t        vocab   = 129280;
    auto                     options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     markov  = torch::zeros({vocab, 1}, options.dtype(torch::kBFloat16));
    spec::SpeculativeSampler sampler(torch::Tensor(), 1);
    for (int64_t batch : {6, 16}) {
        SCOPED_TRACE(batch);
        auto logits = torch::full({batch, vocab}, -std::numeric_limits<float>::max(), options);
        logits.select(1, vocab - 1).zero_();
        auto anchors     = torch::zeros({batch}, options.dtype(torch::kInt32));
        auto temperature = torch::full({batch}, 0.5f, options);
        auto top_p       = torch::full({batch}, 0.8f, options);
        auto output =
            sampler.sampleDSparkDraft(logits, anchors, temperature, {}, top_p, markov, markov, vocab, false, 4096);
        ASSERT_TRUE(output.all_probs_indices.defined());
        EXPECT_EQ(output.all_probs.size(2), 4096);
        auto q =
            torch::zeros({batch, vocab}, options)
                .scatter_(1, output.all_probs_indices.select(1, 0).to(torch::kLong), output.all_probs.select(1, 0));
        EXPECT_TRUE(q.select(1, vocab - 1).eq(1.0f).all().item<bool>());
        EXPECT_TRUE(q.slice(1, 0, vocab - 1).eq(0.0f).all().item<bool>());
        auto tokens = toVec<int32_t>(output.token_ids.cpu());
        ASSERT_EQ(tokens.size(), batch);
        EXPECT_TRUE(std::all_of(tokens.begin(), tokens.end(), [=](int32_t token) { return token == vocab - 1; }));
    }
}
#endif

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
    StreamSpecUpdateInfo spec_update_info{stream_new_tokens, 1, 3, stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->logits_processor_list_.push_back(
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

    if (components.executor->useStreamAsync()) {
        // Async MTP keeps the full verify width before committing the accepted prefix.
        next_draft_input.combo_tokens       = torch::tensor({1, 2}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({2}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states =
            torch::tensor({0.21f, 0.22f, 0.0f, 0.0f}).reshape({2, 2}).to(torch::kCUDA);
    }

    components.fake_target_model->setInputs({target_input});
    components.fake_target_model->setOutputs({target_output});
    components.fake_draft_model->setInputs({next_draft_input});
    components.fake_draft_model->setOutputs({next_draft_output});

    auto next_draft_sampler_output = spec::FastTopKSamplerOutput{
        torch::tensor({0.0f, 0.0f, 1.0f, 0.0f}).reshape({1, 4}), torch::tensor({2}, torch::kInt32).reshape({1, 1})};
    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }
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

    auto status = components.executor->process({stream});
    ASSERT_TRUE(status.ok());
    stream->waitPendingAsyncBookkeeping();

    checkOutput(stream, {0, 1, 2, 1}, {1, 2}, {0.0, 0.0, 1.0, 0.0}, {});
}

TEST_F(MtpExecutorTest, testMultiBatchDecode) {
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

    StreamSpecUpdateInfo spec_update_info1{stream1_new_tokens, 1, 2, stream1_hidden_states, stream1_draft_token_probs};
    StreamSpecUpdateInfo spec_update_info2{stream2_new_tokens, 1, 3, stream2_hidden_states, stream2_draft_token_probs};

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

    next_draft_input.last_hidden_states =
        torch::cat({target_output.all_hidden_states.narrow(0, 0, 1), target_output.all_hidden_states.narrow(0, 5, 5)});

    if (components.executor->useStreamAsync()) {
        // Each stream retains five verify rows, including rejected positions.
        next_draft_input.combo_tokens       = torch::tensor({3, 0, 0, 0, 0, 3, 0, 2, 2, 1}, torch::kInt32);
        next_draft_input.input_lengths      = torch::tensor({5, 5}, torch::kInt32);
        next_draft_input.lm_output_indexes  = torch::tensor({0, 9}, torch::kInt32);
        next_draft_input.last_hidden_states = target_output.all_hidden_states;
        next_draft_output.all_hidden_states =
            torch::tensor({0.1f, 0.11f, 0.0f, 0.0f,  0.0f, 0.0f,  0.0f, 0.0f,  0.0f, 0.0f,
                           1.1f, 1.11f, 1.2f, 1.22f, 1.3f, 1.33f, 1.4f, 1.44f, 1.5f, 1.55f})
                .reshape({10, 2})
                .to(torch::kCUDA);
    }

    components.fake_draft_model->setInputs({draft_input_1, draft_input_2, draft_input_3, next_draft_input});
    components.fake_draft_model->setOutputs({draft_output_1, draft_output_2, draft_output_3, next_draft_output});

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

    if (components.executor->useStreamAsync()) {
        next_draft_sampler_output.token_ids = next_draft_sampler_output.token_ids.to(torch::kCUDA);
        next_draft_sampler_output.all_probs = next_draft_sampler_output.all_probs.to(torch::kCUDA);
    }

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
                                   .reshape({(int64_t)(batch_size * (propose_step + 1)), (int64_t)vocab_size});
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

    // Replace models with fake models
    setupFakeModels(components.executor.get(),
                    std::move(components.fake_target_model),
                    std::move(components.fake_draft_model),
                    std::move(components.fake_fast_topk_sampler),
                    std::move(components.fake_speculative_sampler),
                    std::move(components.fake_sampler));

    // Verify executor was created successfully
    auto status = components.executor->process({stream1, stream2});
    ASSERT_TRUE(status.ok());
    stream1->waitPendingAsyncBookkeeping();
    stream2->waitPendingAsyncBookkeeping();

    // check stream result
    checkOutput(stream1, {0, 1, 2, 3, 3}, {3, 1}, {0, 1, 0, 0}, {0.1, 0.11});
    checkOutput(stream2, {3, 2, 1, 3, 0, 2, 2, 1}, {1, 2}, {0.0, 1.0, 0.0, 0.0}, {1.5, 1.55});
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
        torch::tensor({7}, torch::kInt32).reshape({1, 1}), 1, -1, torch::Tensor(), torch::Tensor()};
    update_info.speculative_propose_step = 3;
    update_info.accepted_draft_tokens    = 2;
    stream->specUpdate(update_info);

    EXPECT_EQ((std::vector<int32_t>{7}), toVec<int32_t>(sp_buffer->tokens));
    EXPECT_TRUE(stream->getProposeToken().empty());
    EXPECT_EQ(stream->spIterCount(), 1);
    EXPECT_EQ((std::vector<int32_t>{1, 1, 0}), stream->speculativeAcceptedTokensPerPos());
}

void MtpExecutorTest::runPackedDSparkDecodeCases(const std::vector<std::pair<bool, double>>& cases) {
    constexpr int64_t gamma = 5, vocab = 4, aux_width = 6;
    for (const auto& scenario : cases) {
        const bool   fake   = scenario.first;
        const double budget = scenario.second;
        SCOPED_TRACE(::testing::Message() << "fake=" << fake << " budget=" << budget);
        MtpExecutorTestConfig config;
        config.vocab_size                = vocab;
        config.vocab_size_override       = vocab;
        config.sp_type                   = SP_TYPE_DSPARK;
        config.dspark_mask_token_id      = 0;
        config.gen_num_per_cycle         = gamma;
        config.role_type                 = RoleType::DECODE;
        config.packed_dspark_budget      = budget;
        if (budget != std::floor(budget)) {
            config.dspark_draft_rows_by_batch = {0, static_cast<int64_t>(std::ceil(budget))};
        }
        auto       components            = createMtpExecutorComponents(config);
        auto&      executor              = *components.executor;
        const auto f32                   = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        const auto i32                   = f32.dtype(torch::kInt32);
        executor.dspark_confidence_head_ = torch::zeros({1, 2}, f32);

        // The shared fixture's standalone stream cache uses tag "default",
        // whereas its executor cache uses tag "full". Fake streams materialize
        // zero block tables, so they must use the executor's actual topology,
        // as NormalEngine does when constructing an idle DP stream.
        auto stream_resources          = components.resource_context;
        stream_resources.cache_manager = executor.cache_manager_;
        GenerateStreamPtr stream;
        if (fake) {
            stream = MtpExecutor::createMinFakeDecodeStream(
                gamma, components.model_config, components.runtime_config, stream_resources, vocab, true);
        } else {
            stream = createContextStream(components.model_config, components.runtime_config, stream_resources, {0, 1});
            stream->generateConfig()->random_seed = 7;
            auto sp_buffer                        = std::make_shared<SpeculativeExecutorStreamOutput>();
            sp_buffer->propose_step               = gamma;
            sp_buffer->tokens                     = torch::empty({1, 1}, torch::kInt32);
            stream->setSPOutputBuffer(sp_buffer);
            stream->specUpdate({torch::tensor({{2}}, torch::kInt32), 1, -1, {}, {}});
        }
        stream->generateConfig()->do_sample = false;
        const auto    initial_state         = stream->getMtpAsyncDeviceState();
        const auto    initial_tokens        = stream->getCompleteTokenIds()->completeTokenIdsVec(0);
        const auto    initial_rounds        = stream->spIterCount();
        const bool    packed                = budget < gamma;
        const int64_t rows                  = 1 + static_cast<int64_t>(std::ceil(budget));
        const int32_t anchor                = fake ? 0 : 2;
        const int32_t prefix                = fake ? 1 : 2;

        GptModelInputs proposal_input;
        proposal_input.combo_tokens      = torch::zeros({gamma}, i32);
        proposal_input.combo_tokens[0]   = anchor;
        proposal_input.input_lengths     = torch::tensor({gamma}, i32);
        proposal_input.prefix_lengths    = torch::tensor({prefix}, i32);
        proposal_input.lm_output_indexes = torch::arange(gamma, i32);
        GptModelOutputs proposal_output;
        proposal_output.logits                          = torch::tensor({0.f, 10.f, 0.f, 0.f}, f32).repeat({gamma, 1});
        proposal_output.dspark_confidence_hidden_logits = torch::full({gamma, 1}, -60.f, f32);
        components.fake_draft_model->setInputs({proposal_input});
        components.fake_draft_model->setOutputs({proposal_output});

        // Proposal logits select ID 1 at every step. Both target and feature
        // commit consume zero IDs on idle rounds and the sampled IDs on real rounds.
        std::vector<int32_t> target_tokens(rows, fake ? 0 : 1);
        target_tokens[0] = anchor;
        GptModelInputs target_input;
        target_input.combo_tokens      = torch::tensor(target_tokens, i32);
        target_input.input_lengths     = torch::tensor({rows}, i32);
        target_input.prefix_lengths    = torch::tensor({prefix}, i32);
        target_input.lm_output_indexes = torch::arange(rows, i32);
        std::vector<float> features;
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t layer = 0; layer < 3; ++layer) {
                for (int64_t channel = 0; channel < 2; ++channel) {
                    features.push_back(static_cast<float>(1000 + (prefix + row) * 100 + target_tokens[row] * 10
                                                          + layer * 2 + channel));
                }
            }
        }
        GptModelOutputs target_output;
        target_output.logits                   = torch::arange(rows * vocab, f32).reshape({rows, vocab});
        target_output.all_hidden_states        = torch::full({rows, 2}, -100.f, f32);
        target_output.hidden_states            = target_output.all_hidden_states;
        target_output.mtp_target_hidden_states = torch::tensor(features, f32).reshape({rows, aux_width});
        components.fake_target_model->setMtpTargetHiddenStates(torch::full({gamma + 1, aux_width}, -300.f, f32));
        components.fake_target_model->setInputs({target_input});
        components.fake_target_model->setOutputs({target_output});
        auto commit_input               = target_input;
        commit_input.last_hidden_states = target_output.mtp_target_hidden_states.clone();
        components.fake_draft_prefill_model->setInputs({commit_input});
        components.fake_draft_prefill_model->setOutputs({GptModelOutputs{}});
        const auto check_geometry = [fake, packed](const GptModelInputs& input) {
            EXPECT_EQ(input.is_fake_stream, fake);
            EXPECT_EQ(input.is_packed_target_verify, packed);
        };
        components.fake_target_model->setInputObserver(check_geometry);
        components.fake_draft_prefill_model->setInputObserver(check_geometry);
        if (!fake) {
            // Sampling uses the target's packed rows; Sampler::forward restores
            // gamma+1 output rows before rejection sampling.
            components.fake_sampler->setInputs({SamplerInputs{target_output.logits}});
            SamplerOutput sampled;
            sampled.token_ids = torch::full({rows, 1}, 3, i32);
            sampled.all_probs = torch::zeros({rows, vocab}, f32);
            sampled.all_probs.select(1, 3).fill_(1);
            components.fake_sampler->setOutputs({sampled});
            spec::SpeculativeSamplerOutput accepted;
            accepted.accept_len_cpu          = torch::tensor({1}, torch::kInt32);
            accepted.accept_len              = accepted.accept_len_cpu.to(torch::kCUDA);
            accepted.accept_tokens_cpu       = torch::zeros({1, gamma + 1}, torch::kInt32);
            accepted.accept_tokens_cpu[0][0] = 3;
            accepted.accept_tokens           = accepted.accept_tokens_cpu.to(torch::kCUDA);
            components.fake_speculative_sampler->setOutputs({accepted});
        }
        auto* target_model = components.fake_target_model.get();
        auto* draft_model  = components.fake_draft_model.get();
        auto* commit_model = components.fake_draft_prefill_model.get();
        auto* sampler      = components.fake_sampler.get();
        auto* verifier     = components.fake_speculative_sampler.get();
        if (fake) {
            target_model->setForwardObserver([&] { EXPECT_EQ(stream->async_bookkeeping_->submissions.load(), 0u); });
        }
        setupFakeModels(&executor,
                        std::move(components.fake_target_model),
                        std::move(components.fake_draft_model),
                        std::move(components.fake_fast_topk_sampler),
                        std::move(components.fake_speculative_sampler),
                        std::move(components.fake_sampler),
                        std::move(components.fake_draft_prefill_model));
        const auto status = executor.process({stream});
        ASSERT_TRUE(status.ok()) << status.ToString();
        executor.spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        EXPECT_EQ(target_model->forwardCount(), 1u);
        EXPECT_EQ(draft_model->forwardCount(), 1u);
        EXPECT_EQ(commit_model->forwardCount(), 1u);
        EXPECT_EQ(sampler->forwardCount(), fake ? 0u : 1u);
        EXPECT_EQ(verifier->forwardCount(), fake ? 0u : 1u);
        if (fake) {
            EXPECT_EQ(stream->async_bookkeeping_->submissions.load(), 0u);
            const auto after = stream->getMtpAsyncDeviceState();
            EXPECT_EQ(after.epoch, initial_state.epoch);
            checkTensorEqual(after.next_seq_len_gpu, initial_state.next_seq_len_gpu);
            checkTensorEqual(after.accept_len_gpu, initial_state.accept_len_gpu);
            EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0), initial_tokens);
            EXPECT_EQ(stream->spIterCount(), initial_rounds);
        } else {
            EXPECT_EQ(stream->getCompleteTokenIds()->completeTokenIdsVec(0), (std::vector<int>{0, 1, 2, 3}));
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkPackedFakeTargetAndCommitKeepRowsAndSeededRealKeepsBoundedRows) {
    runPackedDSparkDecodeCases({{true, 0},
                                {true, 1},
                                {true, 1.25},
                                {true, 3},
                                {true, 4.75},
                                {true, 5},
                                {false, 1},
                                {false, 1.25},
                                {false, 3},
                                {false, 4.75}});
}

TEST_F(MtpExecutorTest, testDSparkPackedFakeBudgetRequiresPureFakeDecodeAndIgnoresConfidence) {
    constexpr int64_t batch = 2, gamma = 3, vocab = 4;
    struct Scenario {
        const char* name;
        double      budget;
        bool        first_fake;
        bool        second_fake;
        bool        packed;
        RoleType    role;
        const char* mode;
        bool        expect_lengths;
    };
    const std::vector<Scenario> scenarios = {
        {"zero", 0, true, true, true, RoleType::DECODE, "bounded", true},
        {"uniform_not_confidence_ranked", 1, true, true, true, RoleType::DECODE, "bounded", true},
        {"fractional", 1.125, true, true, true, RoleType::DECODE, "bounded", true},
        {"rounds_to_full", 2.8, true, true, true, RoleType::DECODE, "bounded", true},
        {"full_width", gamma, true, true, true, RoleType::DECODE, "bounded", false},
        {"unconfigured", -1, true, true, true, RoleType::DECODE, "bounded", false},
        {"fake_then_real", 1, true, false, true, RoleType::DECODE, "bounded", false},
        {"real_then_fake", 1, false, true, true, RoleType::DECODE, "bounded", false},
        {"dense", 1, true, true, false, RoleType::DECODE, "bounded", false},
        {"fusion", 1, true, true, true, RoleType::PDFUSION, "bounded", false},
        {"off", 1, true, true, true, RoleType::DECODE, "off", false},
        {"real_off", 1, false, false, true, RoleType::DECODE, "off", false},
        {"observe", 1, true, true, true, RoleType::DECODE, "observe", false},
    };
    for (const auto& scenario : scenarios) {
        SCOPED_TRACE(scenario.name);
        MtpExecutorTestConfig config;
        config.vocab_size                = vocab;
        config.vocab_size_override       = vocab;
        config.sp_type                   = SP_TYPE_DSPARK;
        config.dspark_mask_token_id      = 0;
        config.gen_num_per_cycle         = gamma;
        config.role_type                 = RoleType::DECODE;
        if (scenario.budget != std::floor(scenario.budget)) {
            config.packed_dspark_budget       = scenario.budget;
            config.dspark_draft_rows_by_batch = {0,
                                                 static_cast<int64_t>(std::ceil(scenario.budget)),
                                                 static_cast<int64_t>(std::ceil(batch * scenario.budget))};
        }
        auto       components            = createMtpExecutorComponents(config);
        auto&      executor              = *components.executor;
        const auto f32                   = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        const auto i32                   = f32.dtype(torch::kInt32);
        executor.dspark_confidence_mode_ = scenario.mode;
        executor.dspark_verify_budget_   = scenario.budget;
        executor.dspark_confidence_head_ = torch::zeros({1, 2}, f32);
        executor.dspark_packed_verify_   = scenario.packed;
        executor.role_type_              = scenario.role;
        std::list<GenerateStreamPtr> streams;
        for (bool fake : {scenario.first_fake, scenario.second_fake}) {
            auto stream = createContextStream(
                components.model_config, components.runtime_config, components.resource_context, {0, 1});
            stream->setIsFakeStream(fake);
            stream->generateConfig()->do_sample = false;
            streams.push_back(std::move(stream));
        }
        StreamGroups    groups(streams);
        GptModelOutputs proposal;
        proposal.logits = torch::tensor({0.f, 10.f, 0.f, 0.f}, f32).repeat({batch * gamma, 1});
        // Confidence ranking would assign [2,0], whereas pure fake geometry
        // must use [1,1] and remain independent of dummy scores/identities.
        proposal.dspark_confidence_hidden_logits =
            torch::tensor({60.f, 60.f, 60.f, -60.f, -60.f, -60.f}, f32).reshape({batch * gamma, 1});
        components.fake_draft_model->setSkipInputCheck(true);
        components.fake_draft_model->setOutputs({proposal});
        executor.setTargetModel(std::move(components.fake_target_model));
        executor.setDraftModel(std::move(components.fake_draft_model));
        executor.setDraftPrefillModel(std::move(components.fake_draft_prefill_model));
        GptModelInputs input;
        input.combo_tokens   = torch::zeros({batch * gamma}, i32);
        input.input_lengths  = torch::full({batch}, gamma, i32);
        input.prefix_lengths = torch::full({batch}, 1, i32);
        input.is_fake_stream = scenario.first_fake || scenario.second_fake;
        DSparkRoundState round;
        round.anchors = torch::zeros({batch}, i32);
        SamplerOutput draft;
        int64_t       forward_us = 0;
        const auto    plan       = executor.runDSparkProposal(input, groups, round, draft, forward_us);
        const bool pure_fake = scenario.first_fake && scenario.second_fake;
        checkTensorEqual(draft.token_ids, torch::full({batch, gamma}, pure_fake ? 0 : 1, i32));
        ASSERT_EQ(draft.valid_draft_lengths.defined(), scenario.expect_lengths);
        if (scenario.expect_lengths) {
            EXPECT_TRUE(draft.valid_draft_lengths.is_cuda());
            EXPECT_EQ(draft.valid_draft_lengths.scalar_type(), torch::kInt32);
            EXPECT_TRUE(draft.valid_draft_lengths.is_contiguous());
            const int64_t expected = static_cast<int64_t>(std::ceil(batch * scenario.budget));
            EXPECT_EQ(plan.draft_budget, expected);
            checkTensorEqual(draft.valid_draft_lengths, torch::tensor({(expected + 1) / 2, expected / 2}, i32));
        }
    }
}

TEST_F(MtpExecutorTest, testDispatchStatePrepareKernel) {
    // Test invokeMtpDispatchStatePrepare correctness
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

    // Verify next_seq_len = prev_seq_len + accept_len
    auto expected_next = (prev_seq_len + accept_len).cpu();
    auto actual_next   = next_seq_len.cpu();
    EXPECT_TRUE(torch::equal(actual_next, expected_next)) << "next_seq_len mismatch:\n"
                                                          << actual_next << "\nvs expected:\n"
                                                          << expected_next;

    // Verify hidden_idx = accept_len - 1
    auto expected_idx = (accept_len.to(torch::kInt64) - 1).cpu();
    auto actual_idx   = hidden_idx.cpu();
    EXPECT_TRUE(torch::equal(actual_idx, expected_idx)) << "hidden_idx mismatch:\n"
                                                        << actual_idx << "\nvs expected:\n"
                                                        << expected_idx;
}

#if USING_CUDA
TEST_F(MtpExecutorTest, testDispatchStatePrepareRowsMixedAndReordered) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    for (const int64_t batch_size : {1, 16, 32, 64, 65, 129}) {
        SCOPED_TRACE(batch_size);
        std::vector<int32_t> source_values(batch_size * 2);
        std::vector<int32_t> accepted_values(batch_size);
        std::vector<int32_t> expected_prev(batch_size);
        std::vector<int32_t> expected_next(batch_size);
        std::vector<int64_t> expected_hidden(batch_size);
        for (int64_t i = 0; i < batch_size * 2; ++i) {
            source_values[i] = static_cast<int32_t>(1000 + i);
        }
        auto                        source = torch::tensor(source_values, cuda_i32);
        std::vector<MtpSequenceRow> rows;
        rows.reserve(batch_size);
        for (int64_t i = 0; i < batch_size; ++i) {
            accepted_values[i] = static_cast<int32_t>(i % 6 + 1);
            if (i % 3 == 0) {
                expected_prev[i] = static_cast<int32_t>(200 + i);
                rows.push_back({nullptr, expected_prev[i]});
            } else {
                // Simulate compaction/reordering from a strided previous batch.
                const int64_t source_index = 2 * (batch_size - i) - 1;
                expected_prev[i]           = source_values[source_index];
                rows.push_back({source.data_ptr<int32_t>() + source_index, -1});
            }
            expected_next[i]   = expected_prev[i] + accepted_values[i];
            expected_hidden[i] = accepted_values[i] - 1;
        }

        auto accepted = torch::tensor(accepted_values, cuda_i32);
        auto prev     = torch::empty({batch_size}, cuda_i32);
        auto next     = torch::empty({batch_size}, cuda_i32);
        auto hidden   = torch::empty({batch_size}, cuda_i64);
        invokeMtpDispatchStatePrepareRows(
            rows, accepted, prev, next, hidden, at::cuda::getCurrentCUDAStream().stream());

        EXPECT_EQ(expected_prev, toVec<int32_t>(prev));
        EXPECT_EQ(expected_next, toVec<int32_t>(next));
        EXPECT_EQ(expected_hidden, toVec<int64_t>(hidden));
    }
}

TEST_F(MtpExecutorTest, testDispatchStatePrepareRowsGraphOwnsLaunchArguments) {
    constexpr int64_t           batch_size = 65;
    const auto                  cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto                  cuda_i64   = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    auto                        source     = torch::full({batch_size}, 900, cuda_i32);
    auto                        accepted   = torch::full({batch_size}, 3, cuda_i32);
    auto                        prev       = torch::empty({batch_size}, cuda_i32);
    auto                        next       = torch::empty({batch_size}, cuda_i32);
    auto                        hidden     = torch::empty({batch_size}, cuda_i64);
    std::vector<MtpSequenceRow> rows(batch_size);
    for (int64_t i = 0; i < batch_size; ++i) {
        rows[i] = i % 2 == 0 ? MtpSequenceRow{nullptr, 700} : MtpSequenceRow{source.data_ptr<int32_t>() + i, 0};
    }

    cudaStream_t capture_stream;
    ASSERT_EQ(cudaSuccess, cudaStreamCreateWithFlags(&capture_stream, cudaStreamNonBlocking));
    // Prime the module before capture and order the setup against this stream.
    ASSERT_EQ(cudaSuccess, cudaDeviceSynchronize());
    invokeMtpDispatchStatePrepareRows(rows, accepted, prev, next, hidden, capture_stream);
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(capture_stream));
    ASSERT_EQ(cudaSuccess, cudaStreamBeginCapture(capture_stream, cudaStreamCaptureModeGlobal));
    invokeMtpDispatchStatePrepareRows(rows, accepted, prev, next, hidden, capture_stream);
    cudaGraph_t graph;
    ASSERT_EQ(cudaSuccess, cudaStreamEndCapture(capture_stream, &graph));
    cudaGraphExec_t graph_exec;
    ASSERT_EQ(cudaSuccess, cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Captured nodes must own both descriptor chunks, including host fallbacks.
    rows.assign(batch_size, MtpSequenceRow{nullptr, -12345});
    ASSERT_EQ(cudaSuccess, cudaGraphLaunch(graph_exec, capture_stream));
    ASSERT_EQ(cudaSuccess, cudaStreamSynchronize(capture_stream));
    std::vector<int32_t> expected_prev(batch_size);
    std::vector<int32_t> expected_next(batch_size);
    for (int64_t i = 0; i < batch_size; ++i) {
        expected_prev[i] = i % 2 == 0 ? 700 : 900;
        expected_next[i] = expected_prev[i] + 3;
    }
    EXPECT_EQ(expected_prev, toVec<int32_t>(prev));
    EXPECT_EQ(expected_next, toVec<int32_t>(next));
    EXPECT_EQ(std::vector<int64_t>(batch_size, 2), toVec<int64_t>(hidden));
    EXPECT_EQ(cudaSuccess, cudaGraphExecDestroy(graph_exec));
    EXPECT_EQ(cudaSuccess, cudaGraphDestroy(graph));
    EXPECT_EQ(cudaSuccess, cudaStreamDestroy(capture_stream));
}
#endif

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
    cudaDeviceSynchronize();

    // Benchmark batched approach (fused kernel)
    auto start_batched = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iterations; i++) {
#if USING_CUDA
        invokeMtpDispatchStatePrepare(
            accept_len, prev_seq_len, next_seq_len, hidden_idx, batch_size, at::cuda::getCurrentCUDAStream().stream());
#endif
    }
    cudaDeviceSynchronize();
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
    cudaDeviceSynchronize();
    auto end_scalar = std::chrono::high_resolution_clock::now();
    auto us_scalar  = std::chrono::duration_cast<std::chrono::microseconds>(end_scalar - start_scalar).count();

    double speedup = static_cast<double>(us_scalar) / static_cast<double>(us_batched);
    RTP_LLM_LOG_INFO("[dispatch-bench] batch_size=%ld iterations=%d", batch_size, iterations);
    RTP_LLM_LOG_INFO(
        "[dispatch-bench] batched: %ld us total, %.2f us/iter", us_batched, (double)us_batched / iterations);
    RTP_LLM_LOG_INFO("[dispatch-bench] scalar:  %ld us total, %.2f us/iter", us_scalar, (double)us_scalar / iterations);
    RTP_LLM_LOG_INFO("[dispatch-bench] speedup: %.1fx", speedup);
}

// MTP-incompatible stateful processor: main's capability contract makes the
// stream (not the whole engine step) fail, so decodeStep must keep running.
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
    StreamSpecUpdateInfo spec_update_info{stream_new_tokens, 1, 3, stream_hidden_states, stream_draft_token_probs};

    GenerateStreamPtr stream = createDecodeStream(
        components.model_config, components.runtime_config, components.resource_context, {0, 1}, spec_update_info);
    stream->logits_processor_list_.push_back(std::make_shared<IncompatibleMtpProcessor>());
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

    auto status = components.executor->process({stream});
    EXPECT_TRUE(status.ok());
    EXPECT_TRUE(stream->hasError());
}

TEST_F(MtpExecutorTest, testProcessedTargetLogprobsSelectAcceptedReplacementAndBonusRows) {
    // Target p differs from the residual used to draw a replacement token.
    // Dense row 1 is rejected; rows 4..6 are accepted plus the bonus of another request.
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto          options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        SamplerOutput target;
        target.all_probs         = torch::tensor({{0.7f, 0.2f, 0.1f},
                                                  {0.1f, 0.6f, 0.3f},
                                                  {0.2f, 0.3f, 0.5f},
                                                  {0.4f, 0.5f, 0.1f},
                                                  {0.3f, 0.1f, 0.6f},
                                                  {0.2f, 0.7f, 0.1f},
                                                  {0.6f, 0.3f, 0.1f},
                                                  {0.2f, 0.2f, 0.6f}},
                                         options);
        target.all_probs_indices = torch::tensor({{10, 30, 50},
                                                  {50, 10, 30},
                                                  {30, 50, 10},
                                                  {10, 50, 30},
                                                  {50, 30, 10},
                                                  {30, 10, 50},
                                                  {50, 10, 30},
                                                  {30, 50, 10}},
                                                 options.dtype(torch::kInt32));
        auto emitted             = torch::tensor({10, 30, -1, -1, 10, 30, 50, -1}, options.dtype(torch::kInt32));
        auto scores              = captureMtpTargetProbs(target, 2);
        EXPECT_EQ(scores.probs.data_ptr(), target.all_probs.data_ptr());
        EXPECT_FALSE(scores.token_logprobs.defined());
        finalizeSelectedMtpTargetLogprobs(scores, emitted, {0, 1, 4, 5, 6});
        auto expected = torch::tensor({0.7f, 0.3f, 0.6f, 0.2f, 0.6f}, options).log();
        EXPECT_TRUE(torch::allclose(scores.token_logprobs, expected));
        EXPECT_TRUE(torch::equal(
            scores.top_logprob_token_ids,
            torch::tensor({{10, 30}, {10, 30}, {10, 50}, {10, 30}, {50, 10}}, options.dtype(torch::kInt32))));
        EXPECT_TRUE(torch::allclose(
            scores.top_logprobs,
            torch::tensor({{0.7f, 0.2f}, {0.6f, 0.3f}, {0.6f, 0.3f}, {0.7f, 0.2f}, {0.6f, 0.3f}}, options).log()));
        EXPECT_FALSE(scores.probs.defined());
        EXPECT_FALSE(scores.candidate_ids.defined());
        EXPECT_TRUE(scores.finalized());
    }
}

TEST_F(MtpExecutorTest, testProcessedTargetLogprobsDenseAndCompactAgree) {
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto options       = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto probabilities = torch::tensor({{0.2f, 0.0f, 0.8f}, {0.7f, 0.3f, 0.0f}}, options);
        auto ids           = torch::tensor({{4, 1, 6}, {6, 4, 1}}, options.dtype(torch::kInt32));
        auto dense         = torch::zeros({2, 8}, options).scatter_(1, ids.to(torch::kLong), probabilities);
        auto tokens        = torch::tensor({6, 4}, options.dtype(torch::kInt32));
        auto compact       = computeSamplingLogprobs(probabilities, ids, {}, tokens, 2);
        auto full          = computeSamplingLogprobs(dense, {}, {}, tokens, 2);
        EXPECT_TRUE(torch::equal(compact.token_logprobs, full.token_logprobs));
        EXPECT_TRUE(torch::equal(compact.top_logprobs, full.top_logprobs));
        EXPECT_TRUE(torch::equal(compact.top_logprob_token_ids, full.top_logprob_token_ids));
        auto absent = computeSamplingLogprobs(probabilities, ids, {}, torch::tensor({2, -1}, tokens.options()), 0);
        EXPECT_TRUE(torch::isneginf(absent.token_logprobs).all().item<bool>());
        EXPECT_EQ(absent.top_logprobs.sizes(), (torch::IntArrayRef{2, 0}));
    }
}

TEST_F(MtpExecutorTest, testProcessedTargetLogprobsGreedyDoesNotReadProbabilityStorage) {
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto          options = torch::TensorOptions().dtype(torch::kInt32).device(device);
        SamplerOutput target;
        target.token_ids                = torch::tensor({{42}, {7}, {11}}, options);
        target.token_ids_are_point_mass = true;
        auto scores                     = captureMtpTargetProbs(target, 20);
        EXPECT_FALSE(scores.probs.defined());
        finalizeSelectedMtpTargetLogprobs(scores, torch::tensor({42, -1, 11}, options), {0, 2});
        EXPECT_TRUE(scores.token_logprobs.eq(0).all().item<bool>());
        EXPECT_TRUE(scores.top_logprobs.eq(0).all().item<bool>());
        EXPECT_TRUE(torch::equal(scores.top_logprob_token_ids, torch::tensor({{42}, {11}}, options)));
        EXPECT_FALSE(scores.point_mass_token_ids.defined());
    }
}

TEST_F(MtpExecutorTest, testProcessedTargetLogprobsEmptyContentAndTopKBounds) {
    for (auto device : {torch::kCPU, torch::kCUDA}) {
        auto          options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        SamplerOutput target;
        target.all_probs = torch::tensor({{0.5f, 0.3f, 0.2f}}, options);
        auto tokens      = torch::tensor({1}, options.dtype(torch::kInt32));
        auto empty       = captureMtpTargetProbs(target, 2);
        finalizeSelectedMtpTargetLogprobs(empty, tokens, {});
        EXPECT_TRUE(empty.finalized());
        EXPECT_EQ(empty.token_logprobs.numel(), 0);
        EXPECT_EQ(empty.top_logprobs.sizes(), (torch::IntArrayRef{0, 2}));
        EXPECT_EQ(empty.top_logprob_token_ids.sizes(), (torch::IntArrayRef{0, 2}));
        EXPECT_EQ(empty.token_logprobs.device(), tokens.device());
        EXPECT_EQ(empty.top_logprob_token_ids.scalar_type(), torch::kInt32);
        EXPECT_FALSE(empty.source_row_indices_cpu_owner.defined()); // No selected rows were uploaded.
        EXPECT_FALSE(empty.probs.defined());
        for (int64_t k : {-1, 0, 99}) {
            auto scores = captureMtpTargetProbs(target, k);
            finalizeSelectedMtpTargetLogprobs(scores, tokens, {0});
            EXPECT_EQ(scores.maxTopLogprobs(), k > 0 ? 3 : 0);
            EXPECT_NEAR(scores.token_logprobs.item<float>(), std::log(0.3f), 1e-6);
        }
    }
}

TEST_F(MtpExecutorTest, testDSparkExactJointSmallTopKUsesFullVocabularyTopPAndRetainsTies) {
    constexpr int64_t  batch = 4, gamma = 2, vocab = 512;
    std::vector<float> logits(batch * gamma * vocab, -100.0f);
    for (int step = 0; step < gamma; ++step) {
        int64_t row0 = step * vocab, row1 = (gamma + step) * vocab;
        int64_t row2     = (2 * gamma + step) * vocab;
        logits[row0]     = std::log(0.5f);
        logits[row0 + 1] = std::log(0.3f);
        logits[row0 + 2] = std::log(0.19f);
        logits[row0 + 3] = std::log(0.01f);
        logits[row1]     = 3.0f;
        logits[row1 + 1] = 2.0f;
        logits[row1 + 2] = 1.0f;
        for (int i = 0; i < 100; ++i)
            logits[row2 + i] = 5.0f;
        int64_t row3     = (3 * gamma + step) * vocab;
        logits[row3]     = std::log(0.6f);
        logits[row3 + 1] = std::log(0.4f);
        logits[row3 + 2] = std::log(1.0e-8f);
    }
    auto                     f32         = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    auto                     base_logits = torch::tensor(logits).reshape({batch * gamma, vocab}).to(torch::kCUDA);
    auto                     anchors     = torch::zeros({batch}, f32.dtype(torch::kInt32));
    auto                     temperature = torch::ones({batch}, f32);
    auto                     top_k       = torch::tensor({2, 40, 40, 3}, torch::kInt32).to(torch::kCUDA);
    auto                     top_p       = torch::tensor({0.55f, 0.2f, 0.95f, 1.0f}, torch::kFloat32).to(torch::kCUDA);
    auto                     markov      = torch::zeros({vocab, 1}, f32);
    spec::SpeculativeSampler sampler(torch::Tensor(), gamma);
    auto                     output =
        sampler.sampleDSparkDraft(base_logits, anchors, temperature, top_k, top_p, markov, markov, vocab, false, 0, 40);
    auto         q      = output.all_probs.cpu().contiguous();
    const float* values = q.data_ptr<float>();
    for (int step = 0; step < gamma; ++step) {
        const float* a = values + step * vocab;
        const float* b = values + (gamma + step) * vocab;
        const float* c = values + (2 * gamma + step) * vocab;
        const float* d = values + (3 * gamma + step) * vocab;
        EXPECT_NEAR(a[0], 0.625f, 1e-5f);
        EXPECT_NEAR(a[1], 0.375f, 1e-5f);
        for (int i = 2; i < vocab; ++i)
            EXPECT_EQ(a[i], 0.0f);
        EXPECT_NEAR(b[0], 1.0f, 1e-5f);
        for (int i = 1; i < vocab; ++i)
            EXPECT_EQ(b[i], 0.0f);
        for (int i = 0; i < 100; ++i)
            EXPECT_NEAR(c[i], 0.01f, 1e-5f);
        for (int i = 100; i < vocab; ++i)
            EXPECT_EQ(c[i], 0.0f);
        EXPECT_GT(d[2], 0.0f);
        for (int i = 3; i < vocab; ++i)
            EXPECT_EQ(d[i], 0.0f);
    }
}

}  // namespace rtp_llm
