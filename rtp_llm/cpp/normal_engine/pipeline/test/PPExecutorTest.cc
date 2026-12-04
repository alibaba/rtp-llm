/**
 * Single-stage PPExecutor tests, organized by ownership:
 *   Common: construction, warmup, communication waits and profiler boundaries.
 *   First: stream preparation, queued result processing and batch metrics.
 *   Middle: local target execution and activation handoff.
 *   Last: asynchronous result completion, sampling state, target verification and draft execution.
 * Add PD, MTP/EAGLE, DSpARK and TP/CP cases beside the stage behavior they exercise.
 *
 * Each execution case owns one PP stage. Build request-derived plans through gatherExecutionPlan,
 * supply plans/results through the test transport, and observe model calls, state and outgoing results.
 * Prefer process() for orchestration; call helpers directly for focused draft or metric boundaries.
 * TP replay verifies local root/peer ownership and broadcast contents, not real collectives.
 * History equivalence cases rebuild reference inputs from prompts and committed outputs, then compare
 * real sampling probabilities, exact request RNG states and processor state across rounds.
 *
 * Processor transformations, serialization formats and scheduler policy belong in their own tests.
 * PPChunkLifecycleTest connects the scheduler and first-stage result worker with controlled tail replies.
 * Real multi-stage communication belongs in smoke tests.
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <list>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <c10/core/InferenceMode.h>
#include "gtest/gtest.h"
#include <pybind11/embed.h>
#include <torch/extension.h>
#include "torch/all.h"
#include "autil/EnvUtil.h"
#include "autil/TimeUtility.h"
#include "autil/EnvUtil.h"
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include "kmonitor/client/common/MinMaxCalculator.h"
#include "kmonitor/client/core/MetricsCollector.h"

#define private public
#define protected public
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/schedulers/PPScheduler.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorFactory.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorStates.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/engine_base/grammar/XGrammarBackend.h"
#include "rtp_llm/cpp/engine_base/grammar/XGrammarTokenizerInfo.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPExecutor.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPSerialization.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

#undef protected
#undef private

#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"

namespace rtp_llm {

void registerExecCtxOps(pybind11::module& m);

namespace {

template<typename T>
std::vector<T> tensorToVector(const torch::Tensor& tensor) {
    const auto cpu = tensor.cpu().contiguous();
    return std::vector<T>(cpu.data_ptr<T>(), cpu.data_ptr<T>() + cpu.numel());
}

torch::Tensor intTensor(std::vector<int32_t> values) {
    return torch::tensor(std::move(values), torch::kInt32);
}

void dispatchSubmittedResult(PPBatchStreamProcessor&  processor,
                             const StreamGroups&      groups,
                             const PPExecutionResult& result) {
    for (const auto& stream : groups.allStreams()) {
        if (!stream->isFakeStream() && !stream->isPPInflight()) {
            stream->setPPInflight();
        }
    }
    processor.dispatchExecutionResult(PPBatchStreamProcessor::captureExecution(groups), result);
}

/** Snapshot inputs before later forwards and TP broadcasts reuse their storage. */
GptModelInputs snapshotInput(const GptModelInputs& input) {
    auto copy = input;
    for (auto* tensor : {&copy.combo_tokens,
                         &copy.engram_token_windows,
                         &copy.mm_features_spans,
                         &copy.input_lengths,
                         &copy.sequence_lengths,
                         &copy.prefix_lengths,
                         &copy.lm_output_indexes,
                         &copy.combo_position_ids,
                         &copy.last_hidden_states,
                         &copy.request_id,
                         &copy.request_pd_separation,
                         &copy.cache_keys,
                         &copy.kv_cache_block_id,
                         &copy.kv_cache_kernel_block_id}) {
        if (tensor->defined()) {
            auto snapshot = torch::empty_like(*tensor, tensor->options().pinned_memory(tensor->is_pinned()));
            snapshot.copy_(*tensor);
            *tensor = std::move(snapshot);
        }
    }
    return copy;
}

class RecordingDraftModel: public ModelBase {
public:
    GptModelOutputs forward(const GptModelInputs& input) override {
        if (on_forward) {
            on_forward();
        }
        /** Draft inputs may alias the previous output; consume them before reusing hidden_buffer. */
        inputs.push_back(snapshotInput(input));
        const auto step    = static_cast<int64_t>(inputs.size() - 1);
        const auto rows    = input.combo_tokens.numel();
        const auto options = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
        if (!hidden_buffer.defined() || hidden_buffer.size(0) < rows) {
            hidden_buffer = torch::empty({rows, 4}, options);
        }
        hidden_buffer.narrow(0, 0, rows)
            .copy_(torch::arange(rows * 4, options).reshape({rows, 4}) + step * 100 + hidden_offset);
        GptModelOutputs output;
        output.all_hidden_states = hidden_buffer.narrow(0, 0, rows).narrow(1, 0, 2);
        if (input.skip_lm_head) {
            return output;
        }
        const int64_t logit_rows = next_tokens.empty() ? input.input_lengths.numel() : next_tokens.size();
        output.logits            = torch::zeros({logit_rows, 64}, options);
        for (int64_t row = 0; row < logit_rows; ++row) {
            output.logits[row][next_tokens.empty() ? 10 + step * 2 + row : next_tokens[row]] = 100;
        }
        if (scripted_logits.defined()) {
            output.logits = scripted_logits.clone();
        }
        return output;
    }

    torch::Tensor getMtpTargetHiddenStates(int64_t rows) override {
        hidden_requests.push_back(rows);
        return expose_mtp_hidden ? hidden_buffer.narrow(0, 0, rows) : torch::Tensor();
    }

    torch::Tensor getMtpLastHiddenStates(int64_t rows) override {
        last_hidden_requests.push_back(rows);
        return hidden_buffer.index_select(0, inputs.back().lm_output_indexes.to(hidden_buffer.device(), torch::kLong));
    }

    std::string waitCacheStorePublication() override {
        return wait_publication ? wait_publication() : std::string();
    }

    std::function<std::string()> wait_publication;
    std::vector<GptModelInputs>  inputs;
    std::vector<int64_t>         hidden_requests;
    std::vector<int64_t>         last_hidden_requests;
    /** Script model outputs while retaining the executor's real sampling and verification. */
    std::vector<int32_t>  next_tokens;
    std::function<void()> on_forward;
    torch::Tensor         hidden_buffer;
    torch::Tensor         scripted_logits;
    bool                  expose_mtp_hidden = true;
    int64_t               hidden_offset     = 0;
};

/** Keep GPU work pending until the test releases it; timeout also drains a failing test. */
class CudaStreamGate {
public:
    explicit CudaStreamGate(const torch::Stream& stream): stream_(stream) {
        const auto error = cudaLaunchHostFunc(
            cuda_graph::toGraphStream(stream).stream(),
            [](void* arg) {
                auto&                        gate = *static_cast<CudaStreamGate*>(arg);
                std::unique_lock<std::mutex> lock(gate.mutex_);
                gate.entered_ = true;
                gate.cv_.notify_all();
                gate.timed_out_ = !gate.cv_.wait_for(lock, std::chrono::seconds(10), [&] { return gate.released_; });
            },
            this);
        TORCH_CHECK(error == cudaSuccess, cudaGetErrorString(error));
    }

    ~CudaStreamGate() {
        release();
        stream_.synchronize();
    }

    bool waitUntilEntered() {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [&] { return entered_; });
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

    bool timedOut() const {
        return timed_out_.load();
    }

private:
    torch::Stream           stream_;
    std::mutex              mutex_;
    std::condition_variable cv_;
    bool                    entered_  = false;
    bool                    released_ = false;
    std::atomic<bool>       timed_out_{false};
};

/** Block result processing to verify batch ordering; a timeout prevents the test from hanging. */
class ResultTaskGate {
public:
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        entered_ = true;
        cv_.notify_all();
        timed_out_ = !cv_.wait_for(lock, std::chrono::seconds(10), [this] { return released_; });
    }

    bool waitUntilEntered() {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
    }

    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        released_ = true;
        cv_.notify_all();
    }

    bool timedOut() const {
        return timed_out_.load();
    }

private:
    std::mutex              mutex_;
    std::condition_variable cv_;
    bool                    entered_  = false;
    bool                    released_ = false;
    std::atomic<bool>       timed_out_{false};
};

/** A forward with pending GPU work and no CPU consumers, as on non-root or placeholder paths. */
class PendingForwardModel: public ModelBase {
public:
    GptModelOutputs forward(const GptModelInputs&) override {
        submit();
        return {};
    }

    std::function<void()> submit;
};

class RecordingCPTargetModel: public RecordingDraftModel {
public:
    RecordingCPTargetModel(bool cp_enabled, int rank): cp_enabled_(cp_enabled), rank_(rank) {}

    GptModelOutputs forward(const GptModelInputs& input) override {
        auto output = RecordingDraftModel::forward(input);
        hidden_buffer.add_(rank_ * 1000);
        if (cp_enabled_) {
            const auto           global_lengths = tensorToVector<int32_t>(input.input_lengths);
            std::vector<int32_t> local_lengths;
            int64_t              local_rows = 0;
            for (auto length : global_lengths) {
                /** CP2 pads to four tokens before assigning two chunks per rank. */
                const auto local_length = ((length + 3) / 4) * 2;
                local_lengths.push_back(local_length);
                local_rows += local_length;
            }
            /** Match CP's rebinding of model input fields to local CUDA tensors. */
            target_input_lengths      = intTensor(local_lengths);
            auto& local_input         = const_cast<GptModelInputs&>(input);
            local_input.input_lengths = target_input_lengths.to(torch::kCUDA);
            local_input.combo_tokens  = torch::zeros({local_rows}, input.combo_tokens.options().device(torch::kCUDA));
            /** A one-token fake prefill is padded to two local CP rows. */
            if (hidden_buffer.size(0) < local_rows) {
                hidden_buffer =
                    torch::arange(local_rows * 4, hidden_buffer.options()).reshape({local_rows, 4}) + rank_ * 1000;
            } else {
                hidden_buffer = hidden_buffer.narrow(0, 0, local_rows);
            }
        }
        output.all_hidden_states = hidden_buffer.narrow(1, 0, 2);
        return output;
    }

    torch::Tensor getMtpTargetHiddenStates(int64_t rows) override {
        hidden_requests.push_back(rows);
        return rows < 0 ? hidden_buffer : hidden_buffer.narrow(0, 0, rows);
    }

    torch::Tensor target_input_lengths;

private:
    bool cp_enabled_;
    int  rank_;
};

/** The two fixed-role wrappers share a call log so ordering assertions cover COMMIT then PROPOSE. */
struct RecordingDSparkCalls {
    torch::Tensor                scripted_logits;
    std::function<void()>        on_forward;
    std::function<std::string()> wait_publication;
    std::vector<GptModelInputs>  inputs;
};

class RecordingDSparkModel: public ModelBase {
public:
    RecordingDSparkModel(PyModelRole role, int64_t propose_step, std::shared_ptr<RecordingDSparkCalls> calls):
        role_(role), propose_step_(propose_step), calls_(std::move(calls)) {}

    GptModelOutputs forward(const GptModelInputs& input) override {
        if (calls_->on_forward) {
            calls_->on_forward();
        }
        calls_->inputs.push_back(snapshotInput(input));

        GptModelOutputs output;
        EXPECT_EQ(input.last_hidden_states.defined(), role_ == PyModelRole::DRAFT_COMMIT);
        if (role_ == PyModelRole::DRAFT_PROPOSE && !input.skip_lm_head) {
            const auto batch_size = input.input_lengths.numel();
            output.logits         = torch::full({batch_size * propose_step_, 64},
                                        -100.0f,
                                        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
            for (int64_t row = 0; row < batch_size * propose_step_; ++row) {
                output.logits[row][10 + row] = 100.0f;
            }
            if (calls_->scripted_logits.defined()) {
                output.logits = calls_->scripted_logits.clone();
            }
        }
        return output;
    }

    torch::Tensor getMtpTargetHiddenStates(int64_t) override {
        ADD_FAILURE() << "DSpARK draft output must not enter the MTP hidden handoff";
        return torch::Tensor();
    }

    torch::Tensor getMtpLastHiddenStates(int64_t) override {
        ADD_FAILURE() << "DSpARK COMMIT does not return MTP decode hidden";
        return torch::Tensor();
    }

    std::string waitCacheStorePublication() override {
        EXPECT_EQ(role_, PyModelRole::DRAFT_COMMIT);
        return calls_->wait_publication ? calls_->wait_publication() : std::string();
    }

private:
    const PyModelRole                     role_;
    const int64_t                         propose_step_;
    std::shared_ptr<RecordingDSparkCalls> calls_;
};

class RecordingLogitsProcessor: public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return process_error;
    }

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        if (verify_error.has_value()) {
            return verify_error.value();
        }
        return static_cast<int>(request.propose_step);
    }

    void updateMultiSeqStatus(const std::vector<int>&) override {}

    MtpProcessorCapability mtpCapability() const override {
        return {mtp_supported ? MtpProcessorMode::SPEC_VERIFY : MtpProcessorMode::UNSUPPORTED,
                "test processor capability"};
    }

    std::optional<ErrorInfo> updateStatus(const torch::Tensor& new_tokens, int32_t) override {
        if (on_update) {
            on_update();
        }
        committed_tokens.push_back(new_tokens.clone());
        return update_error;
    }

    std::vector<torch::Tensor> committed_tokens;
    std::function<void()>      on_update;
    bool                       mtp_supported = true;
    std::optional<ErrorInfo>   process_error;
    std::optional<ErrorInfo>   verify_error;
    std::optional<ErrorInfo>   update_error;
};

/** Observe a single stage's activation boundary; no neighboring executor is created. */
class RecordingStageModel: public RecordingDraftModel {
public:
    explicit RecordingStageModel(const ParallelismConfig& config):
        is_last_stage_(config.pp_rank == config.pp_size - 1) {}

    GptModelOutputs forward(const GptModelInputs& input) override {
        has_input.push_back(!input.pp_intermediates.empty());
        if (!input.pp_intermediates.empty()) {
            received_hidden.push_back(input.pp_intermediates.at("hidden_states").clone());
        }
        auto output = RecordingDraftModel::forward(input);
        if (!is_last_stage_) {
            auto hidden                              = output.all_hidden_states;
            output                                   = GptModelOutputs{};
            output.pp_intermediates["hidden_states"] = std::move(hidden);
        }
        has_output.push_back(!output.pp_intermediates.empty());
        return output;
    }

    PPIntermediateTensors makePPWarmUpInputTensors(const GptModelInputs& input, bool) override {
        ++warmup_inputs;
        const auto hidden = torch::full(
            {input.combo_tokens.numel(), 2}, 7.0, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
        return {{{"hidden_states", hidden}}};
    }

    void releaseBuffers() override {
        ++releases;
        if (on_release) {
            on_release();
        }
    }

    std::vector<bool>          has_input;
    std::vector<bool>          has_output;
    std::vector<torch::Tensor> received_hidden;
    int                        warmup_inputs = 0;
    int                        releases      = 0;
    std::function<void()>      on_release;

private:
    const bool is_last_stage_;
};

struct WorkState {
    int  waits     = 0;
    int  destroyed = 0;
    bool completed = false;
    bool fail      = false;
};

/** Controllable completion and failures keep lifetime tests independent of backend timing. */
class RecordingWork: public P2PWork {
public:
    explicit RecordingWork(std::shared_ptr<WorkState> state): state_(std::move(state)) {}

    ~RecordingWork() override {
        ++state_->destroyed;
    }

    void wait() override {
        ++state_->waits;
        if (state_->fail) {
            throw std::runtime_error("peer disconnected");
        }
        state_->completed = true;
    }

    bool isCompleted() override {
        return state_->completed;
    }

private:
    std::shared_ptr<WorkState> state_;
};

class InMemoryP2PWork final: public P2PWork {
public:
    explicit InMemoryP2PWork(torch::Tensor tensor, std::function<void(const torch::Tensor&)> on_wait = {}):
        tensor_(std::move(tensor)), on_wait_(std::move(on_wait)) {
        if (tensor_.is_cuda()) {
            ready_.emplace(cuda_graph::makeGraphEvent());
            ready_->record(cuda_graph::graphGetCurrentStream());
        }
    }

    /** Match CUDA Work::wait: order the caller's stream after the submitted copy. */
    void wait() override {
        if (on_wait_) {
            on_wait_(tensor_);
        }
        if (ready_) {
            ready_->block(cuda_graph::graphGetCurrentStream());
        }
        waited_ = true;
    }

    bool isCompleted() override {
        /** CUDA copies expose event completion; CPU work mirrors Gloo's wait-driven completion state. */
        return ready_ ? ready_->query() : waited_;
    }

    const torch::Tensor& tensor() const {
        return tensor_;
    }

private:
    torch::Tensor                             tensor_;
    std::function<void(const torch::Tensor&)> on_wait_;
    std::optional<torch::Event>               ready_;
    bool                                      waited_ = false;
};

class InMemoryPPTransport: public PPTransport {
public:
    void enqueueObject(const torch::Tensor& payload) {
        std::lock_guard<std::mutex> lock(receive_mutex_);
        received_tensors.push_back(torch::tensor({payload.numel()}, torch::kInt64));
        received_tensors.push_back(payload);
        receive_cv_.notify_one();
    }

    std::unique_ptr<PPCommTicket> asyncSend(const torch::Tensor& tensor, const std::string& group_name) override {
        if (on_send) {
            on_send(tensor);
        }
        sent_tensors.push_back(tensor.clone());
        sent_groups.push_back(group_name);
        return std::make_unique<PPCommTicket>(std::make_unique<InMemoryP2PWork>(tensor, on_send_wait));
    }

    std::unique_ptr<PPCommTicket> asyncReceive(torch::Tensor& tensor, const std::string& group_name) override {
        if (on_receive) {
            on_receive(tensor);
        }
        if (group_name == kPPResultGroupName) {
            return std::make_unique<PPCommTicket>(
                std::make_unique<InMemoryP2PWork>(tensor, [this](torch::Tensor target) {
                    torch::Tensor source;
                    {
                        std::unique_lock<std::mutex> lock(receive_mutex_);
                        receive_cv_.wait(lock, [this] { return receive_index.load() < received_tensors.size(); });
                        source = received_tensors.at(receive_index++);
                    }
                    target.copy_(source);
                    if (on_wait) {
                        on_wait(target);
                    }
                }));
        }
        const auto& source = received_tensors.at(receive_index++);
        tensor.copy_(source, /*non_blocking=*/source.is_pinned());
        return std::make_unique<PPCommTicket>(std::make_unique<InMemoryP2PWork>(tensor, on_wait));
    }

    std::vector<torch::Tensor>                received_tensors;
    std::vector<torch::Tensor>                sent_tensors;
    std::vector<std::string>                  sent_groups;
    std::atomic<size_t>                       receive_index{0};
    std::function<void(const torch::Tensor&)> on_receive;
    std::function<void(const torch::Tensor&)> on_send;
    std::function<void(const torch::Tensor&)> on_send_wait;
    std::function<void(const torch::Tensor&)> on_wait;

private:
    std::mutex              receive_mutex_;
    std::condition_variable receive_cv_;
};

/** Replay root broadcasts through the real TP input packing and non-root unpacking paths. */
class ReplayTpBroadcast {
public:
    ReplayTpBroadcast() {
        ops_ = py::module_::import("types").attr("ModuleType")("pp_draft_sync_test").cast<py::module_>();
        registerExecCtxOps(ops_);
        const auto unused = py::cpp_function([](py::args) { ADD_FAILURE() << "unexpected collective"; });
        ops_.attr("register_comm_ops")(
            py::cpp_function([this](const std::vector<torch::Tensor>& tensors, int64_t root, int mode) {
                EXPECT_EQ(root, 0);
                EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                if (on_broadcast) {
                    on_broadcast();
                }
                if (!replay_) {
                    std::vector<torch::Tensor> buffers;
                    for (const auto& tensor : tensors) {
                        buffers.push_back(tensor.clone());
                    }
                    broadcasts_.push_back(std::move(buffers));
                } else {
                    const auto& buffers = broadcasts_.at(cursor_++);
                    ASSERT_EQ(tensors.size(), buffers.size());
                    for (size_t i = 0; i < tensors.size(); ++i) {
                        ASSERT_EQ(tensors[i].sizes(), buffers[i].sizes());
                        ASSERT_EQ(tensors[i].scalar_type(), buffers[i].scalar_type());
                        ASSERT_EQ(tensors[i].device(), buffers[i].device());
                        tensors[i].copy_(buffers[i]);
                    }
                }
            }),
            py::cpp_function([this](torch::Tensor status, int op, int mode, py::object dest) {
                EXPECT_EQ(op, static_cast<int>(ReduceOp::Min));
                EXPECT_EQ(mode, static_cast<int>(ParallelMode::TP));
                EXPECT_TRUE(dest.is_none());
                EXPECT_TRUE(static_cast<bool>(reduce_status));
                const bool local_ok = status.item<int32_t>() != 0;
                return torch::full_like(status, reduce_status ? reduce_status(local_ok) : local_ok);
            }),
            unused,
            unused,
            unused);
    }

    ~ReplayTpBroadcast() {
        ops_.attr("clear_comm_ops")();
    }

    void replay() {
        replay_ = true;
        cursor_ = 0;
    }

    size_t position() const {
        return replay_ ? cursor_ : broadcasts_.size();
    }

    size_t size() const {
        return broadcasts_.size();
    }

    std::function<bool(bool)> reduce_status;
    std::function<void()>     on_broadcast;

private:
    py::module_                             ops_;
    std::vector<std::vector<torch::Tensor>> broadcasts_;
    bool                                    replay_ = false;
    size_t                                  cursor_ = 0;
};

}  // namespace

// Metrics ownership tests exercise an already-serving backend, without a
// background heartbeat. Keep startup suppression intact in all other tests.
class ScopedServingMetrics {
public:
    ScopedServingMetrics(): gate_scope_("RTP_LLM_STARTUP_WARMUP_HEALTH_GATE_FILE", "") {
        startKmonServiceStatus(nullptr);
        setKmonServiceServing(true);
    }
    ~ScopedServingMetrics() {
        stopKmonServiceStatus();
    }

private:
    autil::EnvGuard gate_scope_;
};

class PPExecutorTest: public DeviceTestBase {
protected:
    void SetUp() override {
        DeviceTestBase::SetUp();
        previous_backend_ = LogitsProcessorFactory::grammarBackend();
        previous_factory_ = PPExecutor::test_model_factory;
        LogitsProcessorFactory::grammarBackend().reset();
        PPExecutor::test_model_factory = nullptr;
    }

    void TearDown() override {
        LogitsProcessorFactory::grammarBackend() = std::move(previous_backend_);
        PPExecutor::test_model_factory           = std::move(previous_factory_);
        DeviceTestBase::TearDown();
    }

    std::shared_ptr<XGrammarBackend> previous_backend_;
    PPExecutor::ModelFactory         previous_factory_;

    static ModelConfig makeModelConfig() {
        ModelConfig model_config{};
        model_config.special_tokens.eos_token_id = 63;
        model_config.max_seq_len                 = 32;
        model_config.vocab_size                  = 64;
        model_config.input_vocab_size            = 64;
        model_config.num_layers                  = 1;
        model_config.hidden_size                 = 4;
        model_config.attn_config.head_num        = 2;
        model_config.attn_config.kv_head_num     = 2;
        model_config.attn_config.size_per_head   = 2;
        return model_config;
    }

    /** Sampling results require one output and error slot per request, including failed requests. */
    static PPExecutionResult makeInitializedResult(const PPSamplingPlan& plan) {
        PPExecutionResult result;
        const auto        stream_count = plan.request_ids.size(0);
        result.request_ids             = plan.request_ids.to(torch::kCPU).contiguous();
        result.request_errors.assign(stream_count, ErrorInfo::OkStatus());
        result.request_outputs.resize(stream_count);
        return result;
    }

    static EngineInitParams makeMtpParams(size_t num_draft_tokens) {
        EngineInitParams params;
        params.model_id                                 = 0;
        params.model_config_                            = makeModelConfig();
        params.model_config_.num_layers                 = 2;
        params.parallelism_config.pp_size               = 2;
        params.parallelism_config.world_size            = 2;
        params.parallelism_config.pp_stage_layer_counts = {1, 1};
        params.sp_config.type                           = SP_TYPE_MTP;
        params.sp_config.gen_num_per_cycle              = num_draft_tokens;
        params.py_model                                 = py::none();
        params.py_sp_model                              = py::none();
        return params;
    }

    static std::unique_ptr<ProposeModelEngineInitParams> makeMtpProposeParams(const EngineInitParams& params,
                                                                              size_t                  model_count = 1) {
        auto mtp_params = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        for (size_t i = 0; i < model_count; ++i) {
            auto draft                = std::make_unique<EngineInitParams>();
            draft->model_id           = i + 1;
            draft->model_config_      = makeModelConfig();
            draft->parallelism_config = params.parallelism_config;
            draft->sp_config          = params.sp_config;
            draft->py_model           = py::none();
            draft->py_sp_model        = py::none();
            if (params.sp_config.type == SP_TYPE_DSPARK) {
                const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
                draft->gpt_weights.dspark_markov_w1 = torch::zeros({64, 1}, options);
                draft->gpt_weights.dspark_markov_w2 = torch::zeros({64, 1}, options);
            }
            mtp_params->emplace_back(std::move(draft));
        }
        return std::make_unique<ProposeModelEngineInitParams>(
            params.sp_config.type, params.sp_config.gen_num_per_cycle, std::move(mtp_params));
    }

    static GenerateStreamPtr makeStream(const ResourceContext& resource_context,
                                        const ModelConfig&     model_config,
                                        int64_t                request_id,
                                        std::vector<int32_t>   input_ids,
                                        const GenerateConfig&  config) {
        auto input             = std::make_shared<GenerateInput>();
        input->request_id      = request_id;
        input->input_ids       = intTensor(std::move(input_ids));
        input->generate_config = std::make_shared<GenerateConfig>(config);

        RuntimeConfig runtime_config;
        auto          stream =
            std::make_shared<NormalGenerateStream>(input, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    }

    static GenerateStreamPtr makeStream(const ResourceContext& resource_context,
                                        const ModelConfig&     model_config,
                                        int64_t                request_id,
                                        std::vector<int32_t>   input_ids,
                                        int32_t                num_return_sequences,
                                        int32_t                max_new_tokens = 20) {
        GenerateConfig config;
        config.num_return_sequences = num_return_sequences;
        config.max_new_tokens       = max_new_tokens;
        config.do_sample            = false;
        return makeStream(resource_context, model_config, request_id, std::move(input_ids), config);
    }

    static EngineInitParams makeStageParams(int pp_rank, SpeculativeType type = SP_TYPE_NONE, int64_t width = 3) {
        auto params                                     = makeMtpParams(width);
        params.model_config_.num_layers                 = 3;
        params.parallelism_config.pp_size               = 3;
        params.parallelism_config.world_size            = 3;
        params.parallelism_config.pp_stage_layer_counts = {1, 1, 1};
        params.parallelism_config.pp_rank               = pp_rank;
        params.parallelism_config.world_rank            = pp_rank;
        params.sp_config.type                           = type;
        params.sp_config.sp_dspark_mask_token_id        = 63;
        return params;
    }

    static std::shared_ptr<RecordingDSparkCalls> installDSparkModels(PPExecutor& executor, int64_t width) {
        auto calls                   = std::make_shared<RecordingDSparkCalls>();
        executor.draft_commit_model_ = std::make_unique<RecordingDSparkModel>(PyModelRole::DRAFT_COMMIT, width, calls);
        if (executor.role_type_ != RoleType::PREFILL) {
            executor.draft_model_ = std::make_unique<RecordingDSparkModel>(PyModelRole::DRAFT_PROPOSE, width, calls);
        }
        return calls;
    }

    static InMemoryPPTransport* attachTransport(PPExecutor& executor) {
        auto  transport     = std::make_unique<InMemoryPPTransport>();
        auto* wire          = transport.get();
        executor.transport_ = std::move(transport);
        return wire;
    }

    /** Receiver teardown waits for pending work; supply a tail result in tests focused on inputs or forward. */
    static void completeFirstStage(PPExecutor& executor, InMemoryPPTransport& wire) {
        if (executor.warm_up_ || !executor.isFirstStage() || !executor.isStageRoot()) {
            return;
        }
        PPExecutionResult result;
        {
            std::lock_guard<std::mutex> lock(executor.result_recv_mutex_);
            if (!executor.result_recv_processing_ && executor.result_recv_tasks_.empty()) {
                return;
            }
        }
        const auto& plan_payload = wire.sent_tensors.at(1);
        const auto  plan         = pp_serialization::deserializePlan(plan_payload);
        result.request_ids       = plan.request_ids;
        const auto count         = result.request_ids.numel();
        result.new_token_lengths = torch::zeros({count}, torch::kInt32);
        result.request_outputs.resize(count);
        result.request_errors.assign(count, ErrorInfo(ErrorCode::UNKNOWN_ERROR, "test tail completion"));
        wire.enqueueObject(pp_serialization::serializeExecutionResult(result));
        executor.drainPendingResults();
    }

    static PPIntermediateTensors activations(int64_t rows) {
        const auto hidden =
            torch::arange(rows * 2, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)).reshape({rows, 2});
        return {{{"hidden_states", hidden}}};
    }

    static void enqueuePlan(InMemoryPPTransport& wire, const PPExecutionPlan& plan, bool non_root = false) {
        auto lane_plan = plan;
        if (non_root) {
            /** The sender's TP peer owns execution inputs, while sampling and response state stay on root. */
            lane_plan.request_ids   = torch::Tensor();
            lane_plan.sampling_plan = {};
            lane_plan.output_config = {};
            lane_plan.finished_request_ids.clear();
            lane_plan.is_decode                         = false;
            lane_plan.draft_next_position_ids           = torch::Tensor();
            lane_plan.model_input.custom_output_indexes = torch::Tensor();
            lane_plan.model_input.trace_ids.clear();
        }
        wire.enqueueObject(pp_serialization::serializePlan(lane_plan));
        if (!plan.model_input.skip_run) {
            const auto tensors = activations(plan.model_input.combo_tokens.numel());
            wire.enqueueObject(pp_serialization::serializeTensorsMetadata(tensors));
            for (const auto& [name, tensor] : tensors.tensors) {
                /** Preloaded host data is ready before the executor submits receives on its independent stream. */
                wire.received_tensors.push_back(tensor.cpu().pin_memory());
            }
        }
    }

    static PPExecutionPlan makeShutdownPlan() {
        PPExecutionPlan plan;
        plan.model_input.shutdown = true;
        plan.model_input.skip_run = true;
        return plan;
    }

    static PPExecutionResult lastResult(const InMemoryPPTransport& wire) {
        return pp_serialization::deserializeExecutionResult(wire.sent_tensors.back());
    }

    using RequestHistories = std::unordered_map<RequestId, std::vector<std::vector<int32_t>>>;
    using RequestPrompts   = std::unordered_map<RequestId, std::vector<int32_t>>;

    /** Full-history transport preserves sampling state, but has no dependency on the sender's delta cursor. */
    static PPExecutionPlan fullHistoryPlan(const PPExecutionPlan&  delta,
                                           const RequestPrompts&   prompts,
                                           const RequestHistories& histories,
                                           PPExecutor&             reference) {
        auto                 plan = delta;
        std::vector<int32_t> tokens;
        std::vector<int32_t> lengths;
        std::vector<int32_t> input_lengths;
        std::vector<int64_t> offsets{0};
        for (const auto id : tensorToVector<RequestId>(plan.sampling_plan.request_ids)) {
            const auto& sequences = histories.at(id);
            for (const auto& history : sequences) {
                tokens.insert(tokens.end(), history.begin(), history.end());
                lengths.push_back(history.size());
                input_lengths.push_back(prompts.at(id).size());
                offsets.push_back(tokens.size());
            }
            const auto state = reference.sampling_states_.find(id);
            if (state != reference.sampling_states_.end()) {
                state->second.token_history.assign(sequences.size(), {});
            }
        }
        plan.sampling_plan.token_ids        = intTensor(std::move(tokens));
        plan.sampling_plan.token_offsets    = torch::tensor(offsets, torch::kInt64);
        plan.sampling_plan.input_lengths    = intTensor(std::move(input_lengths));
        plan.sampling_plan.sequence_lengths = intTensor(std::move(lengths));
        return plan;
    }

    /** These fixtures exclude EOS/stop tokens and budget clipping, so accepted result prefixes are exactly
     * the stream's committed tokens. Proposals and unused result slots never enter the oracle. */
    static void appendCommittedHistory(const PPExecutionResult& result, RequestHistories& histories) {
        int64_t row = 0;
        for (const auto id : tensorToVector<RequestId>(result.request_ids)) {
            for (auto& history : histories.at(id)) {
                const auto length = result.new_token_lengths[row].item<int32_t>();
                const auto tokens = tensorToVector<int32_t>(result.new_token_ids[row].narrow(0, 0, length));
                history.insert(history.end(), tokens.begin(), tokens.end());
                ++row;
            }
        }
    }

    /** Build stage inputs through the processor so model geometry and history deltas stay consistent. */
    static PPExecutionPlan makePlan(const EngineInitParams&                 params,
                                    bool                                    decode,
                                    bool                                    prefill_only,
                                    std::unordered_map<RequestId, int32_t>& history_lengths) {
        const auto first = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1, prefill_only ? 0 : 20);
        const auto second =
            makeStream(ResourceContext{}, params.model_config_, 202, {3, 4, 5}, 1, prefill_only ? 0 : 20);
        if (decode) {
            first->update({intTensor({7}).reshape({1, 1}), 1}, false);
            second->update({intTensor({8}).reshape({1, 1}), 1}, false);
        }
        PPBatchStreamProcessor processor(params.model_config_,
                                         params.pd_sep_config,
                                         ProfilingDebugLoggingConfig{},
                                         CacheConfig{},
                                         params.sp_config,
                                         false);
        int                    row = 0;
        for (const auto& stream : {first, second}) {
            stream->generateConfig()->pd_separation = params.pd_sep_config.role_type == RoleType::PREFILL;
            if (decode && params.sp_config.type != SP_TYPE_NONE) {
                const auto           width = params.sp_config.gen_num_per_cycle;
                std::vector<int32_t> tokens{7 + row};
                for (int step = 0; step < width; ++step) {
                    tokens.push_back(11 + 10 * row + step);
                }
                auto proposals          = std::make_shared<SpeculativeExecutorStreamOutput>();
                proposals->propose_step = width;
                proposals->tokens       = intTensor(std::move(tokens)).reshape({1, width + 1});
                stream->setSPOutputBuffer(proposals);
            }
            ++row;
        }
        TensorHolder holder;
        auto plan = processor.gatherExecutionPlan(StreamGroups({first, second}), {}, false, history_lengths, holder);
        EXPECT_TRUE(plan.ok()) << plan.status().ToString();
        return std::move(plan.value());
    }

    static PPExecutionPlan makePlan(const EngineInitParams& params, bool decode = false, bool prefill_only = false) {
        std::unordered_map<RequestId, int32_t> history_lengths;
        return makePlan(params, decode, prefill_only, history_lengths);
    }

    static PPExecutionPlan makeChunkPlan(const EngineInitParams& params, int final_count, bool prefill_only = false) {
        std::list<GenerateStreamPtr> streams;
        for (int row = 0; row < 2; ++row) {
            auto tokens =
                row < final_count ?
                    std::vector<int32_t>{1 + row * 10, 2 + row * 10} :
                    std::vector<int32_t>{1 + row * 10, 2 + row * 10, 3 + row * 10, 4 + row * 10, 5 + row * 10};
            auto stream = makeStream(
                ResourceContext{}, params.model_config_, 101 + row * 101, std::move(tokens), 1, prefill_only ? 0 : 8);
            stream->setChunkSize(2);
            stream->generateConfig()->pd_separation = params.pd_sep_config.role_type == RoleType::PREFILL;
            streams.push_back(stream);
        }
        PPBatchStreamProcessor                 processor(params.model_config_,
                                         params.pd_sep_config,
                                         ProfilingDebugLoggingConfig{},
                                         CacheConfig{},
                                         params.sp_config,
                                         false);
        std::unordered_map<RequestId, int32_t> history;
        TensorHolder                           holder;
        auto plan = processor.gatherExecutionPlan(StreamGroups(streams), {}, false, history, holder);
        EXPECT_TRUE(plan.ok()) << plan.status().ToString();
        return std::move(plan.value());
    }

    static void cacheDSparkProposals(PPExecutor& executor, const PPExecutionPlan& plan) {
        if (!executor.is_block_draft_) {
            return;
        }
        const auto batch  = plan.sampling_plan.request_ids.numel();
        const auto width  = executor.propose_step_;
        const auto tokens = plan.model_input.combo_tokens.reshape({batch, width + 1})
                                .narrow(1, 1, width)
                                .to(torch::kCUDA, torch::kLong);
        const auto q = torch::zeros({batch, width, static_cast<int64_t>(executor.draft_vocab_size_)},
                                    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))
                           .scatter_(-1, tokens.unsqueeze(-1), 1.0f);
        const auto* ids = plan.sampling_plan.request_ids.data_ptr<int64_t>();
        for (int64_t row = 0; row < batch; ++row) {
            executor.dspark_q_.emplace(ids[row], q[row]);
        }
    }

    static void enableMetrics(PPExecutor& executor) {
        /** Attach after construction so background TPS threads cannot drain the collectors under test. */
        executor.metrics_reporter_ = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags());
    }

    static GenerateStreamPtr
    makeFakeStream(const EngineInitParams& params, const ResourceContext& resources, bool decode = false) {
        return decode ? PPExecutor::createMinFakeDecodeStream(
                            params.model_config_, params.runtime_config, resources, params.sp_config) :
                        PPExecutor::createMinFakePrefillStream(params.model_config_,
                                                               params.runtime_config,
                                                               resources,
                                                               params.sp_config,
                                                               params.pd_sep_config.role_type);
    }

    static PPExecutionPlan makeFakePlan(const EngineInitParams& params, bool decode) {
        ResourceContext resources;
        resources.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(3, 16, 4, DataType::TYPE_FP16));
        EXPECT_TRUE(resources.cache_manager->init());
        auto                                   stream = makeFakeStream(params, resources, decode);
        PPBatchStreamProcessor                 processor(params.model_config_,
                                         params.pd_sep_config,
                                         ProfilingDebugLoggingConfig{},
                                         resources.cache_manager->cacheConfig(),
                                         params.sp_config,
                                         false);
        const StreamGroups                     groups({stream});
        TensorHolder                           holder;
        std::unordered_map<RequestId, int32_t> history_lengths;
        auto plan = processor.gatherExecutionPlan(groups, {}, false, history_lengths, holder);
        EXPECT_TRUE(plan.ok()) << plan.status().ToString();
        EXPECT_TRUE(history_lengths.empty());
        return std::move(plan.value());
    }

    static std::shared_ptr<RecordingLogitsProcessor> recordState(PPExecutor& executor, int64_t id, int sequences = 1) {
        auto processor = std::make_shared<RecordingLogitsProcessor>();
        executor.sampling_states_[id].token_history.resize(sequences);
        auto& state             = executor.sampling_states_[id].sampling;
        state.logits_processors = {processor};
        state.cum_log_probs     = torch::zeros({sequences}, torch::kFloat32);
        return processor;
    }

    /** A single-request result carrying one new token. */
    static PPExecutionResult makeSingleTokenResult(int64_t request_id, int32_t token) {
        PPExecutionResult result;
        result.request_ids       = torch::tensor({request_id}, torch::kInt64);
        result.new_token_ids     = intTensor({token}).reshape({1, 1});
        result.new_token_lengths = intTensor({1});
        result.request_errors.resize(1);
        result.request_outputs.resize(1);
        return result;
    }

    /** Stage params for a two-rank TP group; world_rank follows the stage * 2 + tp_rank layout. */
    static EngineInitParams
    makeTpStageParams(int pp_rank, int tp_rank, SpeculativeType type = SP_TYPE_NONE, int64_t width = 3) {
        auto params                          = makeStageParams(pp_rank, type, width);
        params.parallelism_config.tp_size    = 2;
        params.parallelism_config.world_size = 6;
        params.parallelism_config.tp_rank    = tp_rank;
        params.parallelism_config.world_rank = pp_rank * 2 + tp_rank;
        return params;
    }

    /** Install the draft model for a speculative type and return its recorded inputs; SP_TYPE_NONE installs nothing. */
    static std::vector<GptModelInputs>* installDraftModel(PPExecutor&           executor,
                                                          SpeculativeType       type,
                                                          int64_t               width,
                                                          std::function<void()> on_forward = {}) {
        if (type == SP_TYPE_DSPARK) {
            auto calls        = installDSparkModels(executor, width);
            calls->on_forward = std::move(on_forward);
            return &calls->inputs;
        }
        if (type == SP_TYPE_NONE) {
            return nullptr;
        }
        auto  draft           = std::make_unique<RecordingDraftModel>();
        draft->on_forward     = std::move(on_forward);
        auto* inputs          = &draft->inputs;
        executor.draft_model_ = std::move(draft);
        return inputs;
    }

    /** Construct a recording model, hand it to the executor, and return it for assertions. */
    template<typename Model, typename... Args>
    static Model* installModel(PPExecutor& executor, Args&&... args) {
        auto  model    = std::make_unique<Model>(std::forward<Args>(args)...);
        auto* recorded = model.get();
        executor.setModel(std::move(model));
        return recorded;
    }

    /** Every slot has released its asynchronous sends. */
    static void expectSlotsDrained(const PPExecutor& executor) {
        for (const auto& batch : executor.slots_) {
            EXPECT_TRUE(batch.plan_sends.empty());
            EXPECT_TRUE(batch.activation_sends.empty());
            EXPECT_TRUE(batch.execution_result_sends.empty());
        }
    }
};

class PPChunkLifecycleTest: public PPExecutorTest {
protected:
    void SetUp() override {
        PPExecutorTest::SetUp();
        params_                                                            = makeStageParams(0);
        params_.model_config_.max_seq_len                                  = 64;
        params_.model_config_.attn_config.tokens_per_block                 = 4;
        params_.runtime_config.max_generate_batch_size                     = 8;
        params_.runtime_config.fifo_scheduler_config.max_batch_tokens_size = 128;
        params_.runtime_config.fifo_scheduler_config.prefill_chunk_size    = 8;
        params_.pd_sep_config.role_type                                    = RoleType::PDFUSION;
        resources_.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(3, 32, 4, DataType::TYPE_FP16));
        ASSERT_TRUE(resources_.cache_manager->init());
        scheduler_ = std::make_unique<PPScheduler>(params_.runtime_config,
                                                   params_.model_config_,
                                                   params_.pd_sep_config,
                                                   params_.parallelism_config,
                                                   params_.sp_config,
                                                   resources_.cache_manager);
        executor_  = std::make_unique<PPExecutor>(params_, resources_.cache_manager, false);
        wire_      = attachTransport(*executor_);
        installModel<RecordingStageModel>(*executor_, params_.parallelism_config);
    }

    void TearDown() override {
        // Release withheld replies even when a fatal assertion ends a case early.
        for (const auto& pending : pending_results_) {
            wire_->enqueueObject(pending.payload);
        }
        pending_results_.clear();
        if (executor_) {
            executor_->drainPendingResults();
            executor_.reset();
        }
        scheduler_.reset();
        resources_.cache_manager.reset();
        PPExecutorTest::TearDown();
    }

    GenerateStreamPtr makeQueuedStream(int64_t id, int prompt_length) {
        auto input                             = std::make_shared<GenerateInput>();
        input->request_id                      = id;
        input->input_ids                       = torch::full({prompt_length}, 3, torch::kInt32);
        input->generate_config                 = std::make_shared<GenerateConfig>();
        input->generate_config->max_new_tokens = 8;
        return std::make_shared<NormalGenerateStream>(
            input, params_.model_config_, params_.runtime_config, resources_, nullptr);
    }

    void submit(const ScheduleOutput& schedule) {
        PPExecutionResult      result;
        std::vector<RequestId> ids;
        int64_t                sample_rows = 0;
        for (const auto& stream : schedule.streams) {
            ids.push_back(stream->streamId());
            if (!stream->isMiddleChunk()) {
                sample_rows += stream->currentBatchSize();
            }
        }
        result.request_ids = torch::tensor(ids, torch::kInt64);
        result.request_errors.assign(ids.size(), ErrorInfo::OkStatus());
        result.request_outputs.resize(ids.size());
        if (sample_rows > 0) {
            result.new_token_ids     = torch::full({sample_rows, 1}, 7, torch::kInt32);
            result.new_token_lengths = torch::ones({sample_rows}, torch::kInt32);
        }
        auto payload = pp_serialization::serializeExecutionResult(result);
        ASSERT_TRUE(executor_->process(schedule).ok());
        pending_results_.push_back({schedule.streams, std::move(payload)});
    }

    void completeNext() {
        ASSERT_FALSE(pending_results_.empty());
        auto pending = std::move(pending_results_.front());
        pending_results_.pop_front();
        std::vector<std::pair<GenerateStreamPtr, size_t>> remaining;
        for (const auto& stream : pending.streams) {
            remaining.emplace_back(stream, stream->pp_inflight_.load() - 1);
        }
        wire_->enqueueObject(pending.payload);
        std::unique_lock<std::mutex> lock(executor_->result_recv_mutex_);
        ASSERT_TRUE(executor_->result_recv_cv_.wait_for(lock, std::chrono::seconds(5), [&] {
            return std::all_of(remaining.begin(), remaining.end(), [](const auto& entry) {
                return entry.first->pp_inflight_.load() == entry.second;
            });
        })) << "released result did not finish dispatch";
    }

    struct PendingResult {
        std::list<GenerateStreamPtr> streams;
        torch::Tensor                payload;
    };
    EngineInitParams             params_;
    ResourceContext              resources_;
    std::unique_ptr<PPScheduler> scheduler_;
    std::unique_ptr<PPExecutor>  executor_;
    InMemoryPPTransport*         wire_ = nullptr;
    std::deque<PendingResult>    pending_results_;
};

class PPExecutorTpTest: public PPExecutorTest {
public:
    /** Keep one Python runtime for the TP callback cases; clear callbacks before teardown. */
    static void SetUpTestSuite() {
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        /** Python's OpenSSL modules must resolve their own symbols before the linked BoringSSL symbols. */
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

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

private:
    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

/** Common construction/configuration contracts. */
TEST_F(PPExecutorTest, FirstLocalMoeLayerUsesStageRange) {
    const int64_t expected[] = {-1, 2, 5};
    for (int stage : {0, 1, 2}) {
        SCOPED_TRACE(stage);
        auto params                                     = makeStageParams(stage);
        params.model_config_.num_layers                 = 8;
        params.model_config_.moe_layer_index            = {2, 4, 5, 7};
        params.parallelism_config.pp_stage_layer_counts = {2, 3, 3};
        PPExecutor executor(params, nullptr, true);
        EXPECT_EQ(executor.firstLocalMoeLayer(params.model_config_), expected[stage]);
        params.model_config_.moe_layer_index.clear();
        EXPECT_EQ(executor.firstLocalMoeLayer(params.model_config_), -1);
    }
}

TEST_F(PPExecutorTest, CommonDenseStageRejectsExpertBalancer) {
    auto params                                     = makeStageParams(0);
    params.model_config_.num_layers                 = 8;
    params.model_config_.moe_style                  = 1;
    params.model_config_.expert_num                 = 2;
    params.model_config_.moe_layer_index            = {2, 4, 5, 7};
    params.parallelism_config.pp_stage_layer_counts = {2, 3, 3};
    params.eplb_config.eplb_mode                    = EplbMode::ALL;
    try {
        PPExecutor executor(params, nullptr, true);
        FAIL() << "PP with EPLB must be rejected";
    } catch (const std::runtime_error& error) {
        EXPECT_NE(std::string(error.what()).find("PP with EPLB is not supported"), std::string::npos);
    }
}

TEST_F(PPExecutorTpTest, CommonPythonTargetIgnoresGenerationPrefillGraphBuckets) {
    /** The embedded test reaches initialize without loading the production extension's type registry. */
    py::class_<torch_ext::PyModelInitResources>(py::module_::import("__main__"), "PyModelInitResources");
    py::dict scope;
    py::exec(R"(
class TargetInitializationProbe:
    @property
    def initialize(self):
        raise RuntimeError("PP target reached eager Python initialization")
)",
             scope);
    for (int stage : {0, 2}) {
        SCOPED_TRACE(stage);
        auto params                                                      = makeStageParams(stage);
        params.parallelism_config.role_type                              = RoleType::PDFUSION;
        params.pd_sep_config.role_type                                   = RoleType::PDFUSION;
        params.hw_kernel_config.enable_cuda_graph                        = true;
        params.hw_kernel_config.generation_prefill_capture_token_buckets = {8, 16};
        params.py_model                                                  = scope["TargetInitializationProbe"]();
        /** Exercise the real wrapper and stop before Python binding casts or graph capture. A missing
         * allow_cuda_graph=false fails the single-device graph check before reaching this probe. */
        try {
            PPExecutor executor(params, nullptr, true);
            FAIL() << "target initialization probe must stop construction";
        } catch (const py::error_already_set& error) {
            EXPECT_NE(std::string(error.what()).find("PP target reached eager Python initialization"),
                      std::string::npos);
        }
    }
}

TEST_F(PPExecutorTest, CommonRejectsTorchSpecCaptureBeforeModelConstruction) {
    bool model_constructed         = false;
    PPExecutor::test_model_factory = [&model_constructed](const GptModelInitParams&) {
        model_constructed = true;
        return std::make_unique<RecordingDraftModel>();
    };
    for (int stage : {0, 1, 2}) {
        for (bool warm_up : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "stage=" << stage << ", warm_up=" << warm_up);
            auto params                                         = makeStageParams(stage);
            params.model_config_.hidden_state_capture_layer_ids = {0};
            try {
                PPExecutor executor(params, nullptr, warm_up);
                FAIL() << "PP accepted TorchSpec hidden-state capture";
            } catch (const std::runtime_error& error) {
                EXPECT_NE(std::string(error.what())
                              .find("pipeline parallelism does not support TorchSpec hidden-state capture"),
                          std::string::npos)
                    << error.what();
            }
            EXPECT_FALSE(model_constructed);
        }
    }
}

TEST_F(PPExecutorTest, CommonRejectsBatchDecodeSchedulerWithOrWithoutWarmup) {
    for (int stage : {0, 1, 2}) {
        for (bool warm_up : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "stage=" << stage << ", warm_up=" << warm_up);
            auto params                                      = makeStageParams(stage);
            params.runtime_config.warm_up                    = warm_up;
            params.runtime_config.use_batch_decode_scheduler = true;
            try {
                PPExecutor executor(params, nullptr, warm_up);
                FAIL() << "PP accepted use_batch_decode_scheduler";
            } catch (const std::runtime_error& error) {
                EXPECT_NE(std::string(error.what()).find("does not support use_batch_decode_scheduler"),
                          std::string::npos)
                    << error.what();
            }
        }
    }
}

TEST_F(PPExecutorTest, CommonAcceptsChunkedPrefillConfiguration) {
    PPExecutor::test_model_factory = [](const GptModelInitParams&) { return std::make_unique<RecordingDraftModel>(); };
    struct StageCase {
        RoleType role;
        int      stage;
    };
    const StageCase cases[] = {{RoleType::PREFILL, 0}, {RoleType::DECODE, 1}, {RoleType::PDFUSION, 2}};
    for (const auto& test_case : cases) {
        for (const int chunk_size : {0, 16}) {
            for (bool warm_up : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "role=" << test_case.role << ", stage=" << test_case.stage
                                                  << ", chunk_size=" << chunk_size << ", warm_up=" << warm_up);
                auto params                                                    = makeStageParams(test_case.stage);
                params.pd_sep_config.role_type                                 = test_case.role;
                params.parallelism_config.role_type                            = test_case.role;
                params.runtime_config.fifo_scheduler_config.prefill_chunk_size = chunk_size;
                EXPECT_NO_THROW({ PPExecutor executor(params, nullptr, warm_up); });
            }
        }
    }
}

TEST_F(PPExecutorTest, CommonBuildsOnlyTheFirstConfiguredDraftModule) {
    auto params                            = makeMtpParams(2);
    params.parallelism_config.pp_rank      = 1;
    params.parallelism_config.world_rank   = 1;
    params.parallelism_config.world_size   = 2;
    auto                propose_params     = makeMtpProposeParams(params, 2);
    std::vector<size_t> constructed_models = {};
    PPExecutor::test_model_factory         = [&constructed_models](const GptModelInitParams& init_params) {
        constructed_models.push_back(init_params.model_id);
        return std::make_unique<RecordingDraftModel>();
    };

    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose_params.get());

    EXPECT_EQ(constructed_models, (std::vector<size_t>{0, 1}));
}

TEST_F(PPExecutorTest, CommonActiveCpAllowsOrdinaryDecodeWithReplicatedKv) {
    for (const auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (const auto role : {RoleType::PREFILL, RoleType::DECODE, RoleType::PDFUSION}) {
            for (const bool kv_sharded : {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << "type=" << type << ", role=" << role << ", kv_sharded=" << kv_sharded);
                auto params                                                  = makeMtpParams(3);
                params.sp_config.type                                        = type;
                params.sp_config.sp_dspark_mask_token_id                     = 63;
                params.pd_sep_config.role_type                               = role;
                params.parallelism_config.role_type                          = role;
                params.parallelism_config.tp_size                            = 2;
                params.parallelism_config.world_size                         = 4;
                params.parallelism_config.prefill_cp_config.method           = CPRotateMethod::ALL_GATHER;
                params.parallelism_config.prefill_cp_config.kv_cache_sharded = kv_sharded;
                if (role == RoleType::PREFILL || (type == SP_TYPE_NONE && !kv_sharded)) {
                    EXPECT_NO_THROW({ PPExecutor executor(params, nullptr, true); });
                } else {
                    try {
                        PPExecutor executor(params, nullptr, true);
                        FAIL() << "active CP accepted speculative or KV-sharded decode";
                    } catch (const std::runtime_error& error) {
                        EXPECT_NE(std::string(error.what())
                                      .find("pipeline parallelism with active CP requires the PREFILL role"),
                                  std::string::npos);
                    }
                }
                if (role == RoleType::DECODE) {
                    params.parallelism_config.prefill_cp_config.method = CPRotateMethod::PREFILL_CP;
                    EXPECT_NO_THROW({ PPExecutor executor(params, nullptr, true); });
                }
            }
        }
    }
}

TEST_F(PPExecutorTest, CommonRejectsNonPositiveSpeculativeWidth) {
    auto params = makeMtpParams(3);
    for (const int64_t width : {-1, 0}) {
        SCOPED_TRACE(width);
        params.sp_config.gen_num_per_cycle = width;
        try {
            PPExecutor executor(params, nullptr, true);
            FAIL() << "expected non-positive speculative width to be rejected";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("PP speculative decoding requires a positive gen_num_per_cycle"),
                      std::string::npos)
                << e.what();
        }
    }
}

/** Common: execution mechanics shared by stages, without constructing a pipeline. */
TEST_F(PPExecutorTest, CommonProfileStartsBeforeActivationReceiveAndSkipsEmptyExecution) {
    auto       params = makeStageParams(2);
    PPExecutor executor(params, nullptr, false);
    auto*      wire = attachTransport(executor);
    enqueuePlan(*wire, makePlan(params));
    PPExecutionPlan empty;
    empty.model_input.skip_run = true;
    enqueuePlan(*wire, empty);
    bool profiling               = false;
    int  starts                  = 0;
    int  finishes                = 0;
    executor.profile_step_start_ = [&] {
        EXPECT_FALSE(profiling);
        EXPECT_EQ(wire->receive_index.load(), 2u);
        profiling = true;
        ++starts;
    };
    executor.profile_step_finish_ = [&] {
        EXPECT_TRUE(profiling);
        EXPECT_TRUE(wire->sent_tensors.empty());
        profiling = false;
        ++finishes;
    };
    auto model        = std::make_unique<RecordingStageModel>(params.parallelism_config);
    model->on_forward = [&] { EXPECT_TRUE(profiling); };
    wire->on_send     = [&](const torch::Tensor&) { EXPECT_FALSE(profiling); };
    executor.setModel(std::move(model));
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_FALSE(profiling);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_EQ(starts, 1);
    EXPECT_EQ(finishes, 1);
    EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
}

TEST_F(PPExecutorTest, CommonWarmupUsesLocalStageInputsWithoutPipelineTraffic) {
    for (int stage : {0, 1, 2}) {
        SCOPED_TRACE(stage);
        auto       params = makeStageParams(stage);
        PPExecutor executor(params, nullptr, true);
        auto*      recorded           = installModel<RecordingStageModel>(executor, params.parallelism_config);
        auto*      wire               = attachTransport(executor);
        int        starts             = 0;
        int        finishes           = 0;
        executor.profile_step_start_  = [&] { ++starts; };
        executor.profile_step_finish_ = [&] { ++finishes; };
        auto stream                   = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
        stream->setIsFakeStream(true);
        ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        EXPECT_EQ(recorded->has_input, std::vector<bool>{stage != 0});
        EXPECT_EQ(recorded->has_output, std::vector<bool>{stage != 2});
        EXPECT_EQ(recorded->warmup_inputs, stage == 0 ? 0 : 1);
        EXPECT_EQ(recorded->releases, 2);
        if (stage != 0) {
            EXPECT_TRUE(torch::equal(recorded->received_hidden[0], torch::full_like(recorded->received_hidden[0], 7)));
        }
        EXPECT_TRUE(wire->sent_tensors.empty());
        EXPECT_EQ(wire->receive_index.load(), 0u);
        EXPECT_TRUE(executor.sampling_states_.empty());
        EXPECT_EQ(starts, 0);
        EXPECT_EQ(finishes, 0);
    }
}

TEST_F(PPExecutorTpTest, CommonWarmupSynchronizesLocallyOnEveryStageWithoutPipelineTraffic) {
    for (int stage : {0, 1, 2}) {
        ReplayTpBroadcast broadcasts;
        for (int rank : {0, 1}) {
            SCOPED_TRACE(testing::Message() << "stage=" << stage << ", tp=" << rank);
            if (rank != 0) {
                broadcasts.replay();
            }
            auto           params = makeTpStageParams(stage, rank);
            PPExecutor     executor(params, nullptr, true);
            auto*          recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
            auto*          wire     = attachTransport(executor);
            ScheduleOutput schedule;
            if (rank == 0) {
                auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
                stream->setIsFakeStream(true);
                schedule.streams = {stream};
            }

            ASSERT_TRUE(executor.process(schedule).ok());
            ASSERT_EQ(recorded->inputs.size(), 1u);
            EXPECT_TRUE(torch::equal(recorded->inputs[0].combo_tokens.cpu(), intTensor({1, 2})));
            EXPECT_TRUE(recorded->inputs[0].is_fake_stream);
            EXPECT_GT(broadcasts.position(), 0u);
            EXPECT_EQ(broadcasts.position(), broadcasts.size());
            EXPECT_TRUE(wire->sent_tensors.empty());
            EXPECT_EQ(wire->receive_index.load(), 0u);
        }
    }
}

TEST_F(PPExecutorTest, CommonChunkWarmupLeavesWindowProgressToCaller) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP}) {
        for (int stage : {0, 1, 2}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", stage=" << stage);
            auto params                                                    = makeStageParams(stage, type);
            params.runtime_config.fifo_scheduler_config.prefill_chunk_size = 4;
            PPExecutor executor(params, nullptr, true);
            auto*      recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
            auto*      wire     = attachTransport(executor);

            auto input             = std::make_shared<GenerateInput>();
            input->request_id      = 101;
            input->input_ids       = intTensor({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
            input->generate_config = std::make_shared<GenerateConfig>();
            ResourceContext context;
            context.role_type = RoleType::PDFUSION;
            auto stream       = std::make_shared<NormalGenerateStream>(
                input, params.model_config_, params.runtime_config, context, nullptr, 0, true);
            stream->setIsFakeStream(true);
            stream->enableWarmupChunkWindow();
            ASSERT_FALSE(stream->hasError());

            for (int prefix : {0, 4, 8}) {
                SCOPED_TRACE(prefix);
                stream->setReuseLength(prefix);
                const int chunk_length = prefix == 8 ? 2 : 4;
                ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
                const auto& model_input = recorded->inputs.back();
                EXPECT_TRUE(model_input.warmup);
                EXPECT_EQ(tensorToVector<int32_t>(model_input.input_lengths), std::vector<int32_t>{chunk_length});
                EXPECT_EQ(tensorToVector<int32_t>(model_input.prefix_lengths), std::vector<int32_t>{prefix});
                EXPECT_EQ(model_input.sequence_lengths.numel(), 0);
                EXPECT_TRUE(torch::equal(model_input.combo_tokens, input->input_ids.narrow(0, prefix, chunk_length)));
                if (stage != 0) {
                    EXPECT_EQ(recorded->received_hidden.back().size(0), chunk_length);
                }
                EXPECT_EQ(stream->reuseLength(), prefix);
                EXPECT_EQ(stream->seqLength(), 10);
                EXPECT_TRUE(stream->isContextStream());
                EXPECT_FALSE(stream->isPPInflight());
                EXPECT_FALSE(stream->hasOutput());
            }
            EXPECT_EQ(recorded->inputs.size(), 3u);
            EXPECT_TRUE(wire->sent_tensors.empty());
            EXPECT_EQ(wire->receive_index.load(), 0u);
            EXPECT_TRUE(executor.result_recv_tasks_.empty());
            EXPECT_TRUE(executor.sampling_states_.empty());
            EXPECT_EQ(executor.draft_model_, nullptr);
        }
    }
}

TEST_F(PPExecutorTest, CommonPlanForwardingPrecedesSlotReuse) {
    for (int stage : {0, 1, 2}) {
        SCOPED_TRACE(stage);
        auto       params = makeStageParams(stage);
        PPExecutor executor(params, nullptr, false);
        auto*      wire               = attachTransport(executor);
        auto       previous_plan      = std::make_shared<WorkState>();
        auto       previous_payload   = std::make_shared<WorkState>();
        auto       other_slot_payload = std::make_shared<WorkState>();
        other_slot_payload->fail      = true;
        auto& slot                    = executor.slots_[executor.current_slot_];
        auto& other_slot              = executor.slots_[(executor.current_slot_ + 1) % executor.slots_.size()];
        auto  add_work                = [](PPTickets& tickets, const std::shared_ptr<WorkState>& state) {
            tickets.push_back(std::make_unique<PPCommTicket>(std::make_unique<RecordingWork>(state)));
        };
        if (stage == 2) {
            add_work(slot.execution_result_sends, previous_payload);
            add_work(other_slot.execution_result_sends, other_slot_payload);
        } else {
            add_work(slot.plan_sends, previous_plan);
            add_work(slot.activation_sends, previous_payload);
            add_work(other_slot.activation_sends, other_slot_payload);
        }
        int new_send_waits = 0;
        wire->on_send_wait = [&](const torch::Tensor&) { ++new_send_waits; };
        wire->on_send      = [&](const torch::Tensor&) {
            if (stage != 2 && wire->sent_tensors.size() < 2) {
                EXPECT_EQ(previous_plan->waits, 0);
                EXPECT_EQ(previous_payload->waits, 0);
                EXPECT_EQ(slot.plan_sends.size(), 1u);
            }
        };
        /** Other slots retain their pending sends. */
        auto* model       = installModel<RecordingStageModel>(executor, params.parallelism_config);
        model->on_forward = [&] {
            EXPECT_EQ(previous_plan->waits, stage == 2 ? 0 : 1);
            EXPECT_EQ(previous_payload->waits, 1);
            EXPECT_EQ(other_slot_payload->waits, 0);
            EXPECT_EQ(other_slot_payload->destroyed, 0);
            EXPECT_EQ(new_send_waits, 0);
            EXPECT_EQ(slot.plan_sends.size(), stage == 2 ? 0u : 2u);
        };
        ScheduleOutput schedule;
        if (stage == 0) {
            schedule.streams = {makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1)};
            schedule.streams.front()->setPPInflight();
        } else {
            enqueuePlan(*wire, makePlan(params));
        }
        ASSERT_TRUE(executor.process(schedule).ok());
        executor.waitLastRun();
        ASSERT_EQ(model->inputs.size(), 1u);
        EXPECT_EQ(new_send_waits, 0);
        /** Draining the slot waits on the current plan. */
        executor.waitAll(slot.plan_sends);
        EXPECT_EQ(new_send_waits, stage == 2 ? 0 : 2);
        executor.waitAll(slot.activation_sends);
        executor.waitAll(slot.execution_result_sends);
        EXPECT_EQ(previous_payload->waits, 1);
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTest, CommonActivationSendsReapedAcrossSlotsIncludingSkippedBatches) {
    for (const bool skip_run : {false, true}) {
        SCOPED_TRACE(skip_run);
        auto       params = makeStageParams(1);
        PPExecutor executor(params, nullptr, false);
        auto*      wire           = attachTransport(executor);
        auto*      model          = installModel<RecordingStageModel>(executor, params.parallelism_config);
        auto       plan           = makePlan(params);
        plan.model_input.skip_run = skip_run;
        enqueuePlan(*wire, plan);

        std::vector<std::shared_ptr<WorkState>> metadata;
        std::vector<std::shared_ptr<WorkState>> pending;
        std::vector<std::shared_ptr<WorkState>> completed;
        for (size_t slot = 1; slot < executor.slots_.size(); ++slot) {
            auto& batch = executor.slots_[slot];
            metadata.push_back(std::make_shared<WorkState>());
            pending.push_back(std::make_shared<WorkState>());
            completed.push_back(std::make_shared<WorkState>());
            completed.back()->completed = true;
            /** Pending metadata and payloads must not retain a later completed snapshot. */
            for (const auto& state : {metadata.back(), pending.back(), completed.back()}) {
                batch.activation_sends.push_back(
                    std::make_unique<PPCommTicket>(std::make_unique<RecordingWork>(state)));
            }
        }

        const auto expect_reclaimed = [&] {
            for (size_t i = 0; i < completed.size(); ++i) {
                EXPECT_EQ(completed[i]->waits, 1);
                EXPECT_EQ(completed[i]->destroyed, 1);
                EXPECT_EQ(metadata[i]->waits, 0);
                EXPECT_EQ(metadata[i]->destroyed, 0);
                EXPECT_EQ(pending[i]->waits, 0);
                EXPECT_EQ(pending[i]->destroyed, 0);
                EXPECT_EQ(executor.slots_[i + 1].activation_sends.size(), 2u);
            }
        };
        model->on_forward = expect_reclaimed;
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        EXPECT_EQ(model->inputs.size(), skip_run ? 0u : 1u);
        expect_reclaimed();

        for (auto& state : pending) {
            state->completed = true;
        }
        executor.reapCompletedActivationSends();
        for (size_t i = 0; i < pending.size(); ++i) {
            EXPECT_EQ(pending[i]->waits, 1);
            EXPECT_EQ(pending[i]->destroyed, 1);
            EXPECT_EQ(metadata[i]->waits, 0);
            EXPECT_EQ(metadata[i]->destroyed, 0);
            auto& tickets = executor.slots_[i + 1].activation_sends;
            ASSERT_EQ(tickets.size(), 1u);
            executor.waitAll(tickets);
            EXPECT_TRUE(tickets.empty());
            EXPECT_EQ(metadata[i]->waits, 1);
            EXPECT_EQ(metadata[i]->destroyed, 1);
        }
    }
}

TEST_F(PPExecutorTest, CommonActivationReapingPropagatesFailureWithoutDroppingRemainingSends) {
    auto       params = makeStageParams(1);
    PPExecutor executor(params, nullptr, false);
    auto       pending   = std::make_shared<WorkState>();
    auto       completed = std::make_shared<WorkState>();
    auto       failed    = std::make_shared<WorkState>();
    auto       later     = std::make_shared<WorkState>();
    completed->completed = true;
    failed->completed    = true;
    failed->fail         = true;
    later->completed     = true;
    auto& tickets        = executor.slots_[1].activation_sends;
    for (const auto& state : {pending, completed, failed, later}) {
        tickets.push_back(std::make_unique<PPCommTicket>(std::make_unique<RecordingWork>(state)));
    }

    EXPECT_THROW(executor.reapCompletedActivationSends(), std::runtime_error);
    EXPECT_EQ(completed->waits, 1);
    EXPECT_EQ(completed->destroyed, 1);
    EXPECT_EQ(failed->waits, 1);
    EXPECT_EQ(failed->destroyed, 0);
    EXPECT_EQ(pending->waits, 0);
    EXPECT_EQ(pending->destroyed, 0);
    EXPECT_EQ(later->waits, 0);
    EXPECT_EQ(later->destroyed, 0);
    EXPECT_EQ(tickets.size(), 3u);
}

TEST_F(PPExecutorTest, CommonActivationSendKeepsSnapshotUntilReclaimedAndMetadataUntilWait) {
    for (bool noncontiguous : {false, true}) {
        SCOPED_TRACE(noncontiguous);
        auto       params = makeStageParams(1);
        PPExecutor executor(params, nullptr, false);
        auto*      wire = attachTransport(executor);
        auto backing    = torch::arange(16, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)).reshape({4, 4});
        auto source     = noncontiguous ? backing.narrow(1, 0, 2) : backing;
        ASSERT_EQ(source.is_contiguous(), !noncontiguous);
        const auto expected = source.clone();
        auto&      tickets  = executor.slots_[0].activation_sends;
        executor.asyncSendTensors({{{"hidden_states", source}}}, tickets);
        ASSERT_EQ(tickets.size(), 3u);
        EXPECT_EQ(wire->sent_groups, (std::vector<std::string>{kPPCpuGroupName, kPPCpuGroupName, kPPDeviceGroupName}));
        EXPECT_TRUE(wire->sent_tensors[0].is_cpu());
        EXPECT_TRUE(wire->sent_tensors[1].is_cpu());
        EXPECT_TRUE(wire->sent_tensors[2].is_cuda());
        auto* work = static_cast<InMemoryP2PWork*>(tickets.back()->work_.get());
        ASSERT_NE(work, nullptr);
        EXPECT_TRUE(work->tensor().is_contiguous());
        EXPECT_NE(work->tensor().data_ptr(), source.data_ptr());

        source.fill_(-1);
        tickets.back()->wait();
        ASSERT_EQ(tickets.back()->work_.get(), work);
        EXPECT_TRUE(torch::equal(work->tensor(), expected));
        executor.reapCompletedActivationSends();
        ASSERT_EQ(tickets.size(), 2u);
        executor.waitAll(tickets);
        EXPECT_TRUE(tickets.empty());
    }
}

TEST_F(PPExecutorTest, CommonActivationReceivesReuseTwoBuffersAcrossForwardsAndSkippedBatches) {
    auto            params = makeStageParams(1);
    PPExecutor      executor(params, nullptr, false);
    auto*           wire  = attachTransport(executor);
    auto*           model = installModel<RecordingStageModel>(executor, params.parallelism_config);
    PPExecutionPlan empty;
    empty.model_input.skip_run = true;
    const std::vector<PPExecutionPlan> plans{
        makePlan(params), makePlan(params), empty, makePlan(params, true), makePlan(params, true), makePlan(params)};
    std::vector<torch::Tensor> expected;
    for (const auto& plan : plans) {
        enqueuePlan(*wire, plan);
        if (!plan.model_input.skip_run) {
            auto& payload = wire->received_tensors.back();
            payload.add_(static_cast<int64_t>(expected.size()) * 100);
            expected.push_back(payload.clone());
        }
    }

    const auto compute_stream = cuda_graph::graphGetCurrentStream();
    EXPECT_NE(cuda_graph::toGraphStream(executor.recv_stream_), compute_stream);
    std::vector<torch::Tensor> received;
    size_t                     waits = 0;
    wire->on_receive                 = [&](const torch::Tensor& tensor) {
        if (tensor.is_cuda()) {
            EXPECT_EQ(cuda_graph::graphGetCurrentStream(), cuda_graph::toGraphStream(executor.recv_stream_));
            received.push_back(tensor);
        }
    };
    wire->on_wait = [&](const torch::Tensor& tensor) {
        if (tensor.is_cuda()) {
            EXPECT_EQ(cuda_graph::graphGetCurrentStream(), compute_stream);
            ++waits;
        }
    };

    size_t executions = 0;
    for (const auto& plan : plans) {
        SCOPED_TRACE(testing::Message() << "executions=" << executions << ", skip_run=" << plan.model_input.skip_run);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        EXPECT_EQ(cuda_graph::graphGetCurrentStream(), compute_stream);
        if (!plan.model_input.skip_run) {
            ++executions;
        }
        ASSERT_EQ(received.size(), executions);
        ASSERT_EQ(model->received_hidden.size(), executions);
        EXPECT_EQ(waits, executions);
        EXPECT_EQ(received.back().sizes().vec(), expected[executions - 1].sizes().vec());
        EXPECT_TRUE(torch::equal(model->received_hidden.back().cpu(), expected[executions - 1]));
        if (executions >= 2) {
            EXPECT_NE(received[0].data_ptr(), received[1].data_ptr());
            EXPECT_TRUE(torch::equal(received[executions - 2].cpu(), expected[executions - 2]));
        }
        if (executions >= 3) {
            EXPECT_EQ(received.back().data_ptr(), received[(executions - 1) % 2].data_ptr());
            EXPECT_EQ(received.back().storage().nbytes(), received[(executions - 1) % 2].storage().nbytes());
        }
    }
    EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
}

TEST_F(PPExecutorTest, FinishWaitsForEarlierSendsAndPropagatesFailures) {
    for (int stage : {1, 2}) {
        for (bool fail : {false, true}) {
            SCOPED_TRACE(testing::Message() << "stage=" << stage << ", fail=" << fail);
            auto       params = makeStageParams(stage);
            PPExecutor executor(params, nullptr, false);
            auto*      wire     = attachTransport(executor);
            auto*      recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
            enqueuePlan(*wire, makeShutdownPlan());

            /** Earlier batches still own sends in slots other than the one used by the terminal plan. */
            std::vector<std::shared_ptr<WorkState>> pending;
            for (size_t slot = 1; slot < executor.slots_.size(); ++slot) {
                auto& batch = executor.slots_[slot];
                for (auto* tickets : {&batch.plan_sends, &batch.activation_sends, &batch.execution_result_sends}) {
                    if ((stage == 2) != (tickets == &batch.execution_result_sends)) {
                        continue;
                    }
                    auto state = std::make_shared<WorkState>();
                    tickets->push_back(std::make_unique<PPCommTicket>(std::make_unique<RecordingWork>(state)));
                    pending.push_back(state);
                }
            }
            pending.back()->fail = fail;
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            EXPECT_TRUE(executor.stopped_);
            for (const auto& state : pending) {
                EXPECT_EQ(state->waits, 0);
            }
            const auto sends    = wire->sent_tensors.size();
            const auto receives = wire->receive_index.load();
            if (fail) {
                EXPECT_THROW((void)executor.finish(), std::runtime_error);
            } else {
                ASSERT_TRUE(executor.finish().ok());
                expectSlotsDrained(executor);
            }
            for (const auto& state : pending) {
                EXPECT_EQ(state->waits, 1);
            }
            EXPECT_TRUE(recorded->inputs.empty());
            EXPECT_EQ(wire->sent_tensors.size(), sends);
            EXPECT_EQ(wire->receive_index.load(), receives);
        }
    }
}

TEST_F(PPExecutorTest, CommonModelExecutionExceptionDoesNotSendSuccessfulOutput) {
    for (int stage : {0, 1, 2}) {
        SCOPED_TRACE(stage);
        auto       params = makeStageParams(stage);
        PPExecutor executor(params, nullptr, false);
        auto*      wire    = attachTransport(executor);
        auto       target  = std::make_unique<RecordingStageModel>(params.parallelism_config);
        target->on_forward = [] { throw std::runtime_error("target forward failed"); };
        executor.setModel(std::move(target));
        ScheduleOutput schedule;
        if (stage == 0) {
            schedule.streams = {makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1)};
            schedule.streams.front()->setPPInflight();
        } else {
            enqueuePlan(*wire, makePlan(params));
        }
        EXPECT_THROW((void)executor.process(schedule), std::runtime_error);
        /** Non-last stages have sent only their plan; no activation/result follows a failed forward. */
        EXPECT_EQ(wire->sent_tensors.size(), stage == 2 ? 0u : 2u);
    }
}

/** First: own scheduled streams and consume the result belonging to each inflight batch. */
TEST_F(PPExecutorTest, FirstSendsHistoryDeltasAndRetiresCursorBeforeRequestIdReuse) {
    auto            params = makeStageParams(0);
    ResourceContext resources;
    resources.cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(3, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(resources.cache_manager->init());
    PPExecutor executor(params, resources.cache_manager, false);
    auto*      wire = attachTransport(executor);
    installModel<RecordingStageModel>(executor, params.parallelism_config);
    auto stream = makeStream(resources, params.model_config_, 101, {1, 2}, 1);
    stream->fakeInitKVBlock(4);

    wire->on_send = [&](const torch::Tensor&) {
        if (wire->sent_tensors.size() < 2) {
            EXPECT_EQ(executor.token_history_lengths_.at(101), 2);
        }
    };
    wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 7)));
    stream->setPPInflight();
    ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    EXPECT_EQ(executor.token_history_lengths_.at(101), 2);
    const auto first = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
    EXPECT_EQ(tensorToVector<int32_t>(first.sampling_plan.token_ids), (std::vector<int32_t>{1, 2}));
    executor.drainPendingResults();
    EXPECT_EQ(stream->seqLength(), 3);
    EXPECT_EQ(executor.token_history_lengths_.at(101), 2);

    const auto sends = wire->sent_tensors.size();
    wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 8)));
    stream->setPPInflight();
    ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    const auto delta = pp_serialization::deserializePlan(wire->sent_tensors.at(sends + 1));
    EXPECT_EQ(tensorToVector<int32_t>(delta.sampling_plan.token_ids), (std::vector<int32_t>{7}));
    EXPECT_EQ(tensorToVector<int64_t>(delta.sampling_plan.token_offsets), (std::vector<int64_t>{0, 1}));
    EXPECT_EQ(executor.token_history_lengths_.at(101), 3);
    executor.drainPendingResults();

    ScheduleOutput cleanup;
    cleanup.finished_request_ids = {101};
    ASSERT_TRUE(executor.process(cleanup).ok());
    EXPECT_TRUE(executor.token_history_lengths_.empty());
    const auto cleanup_plan = pp_serialization::deserializePlan(wire->sent_tensors.back());
    EXPECT_TRUE(cleanup_plan.model_input.skip_run);
    EXPECT_EQ(cleanup_plan.finished_request_ids, cleanup.finished_request_ids);
    auto       reused = makeStream(resources, params.model_config_, 101, {9, 10, 11}, 1);
    const auto fresh  = executor.buildPlan(StreamGroups({reused}), {}, false);
    ASSERT_TRUE(fresh.ok());
    EXPECT_EQ(tensorToVector<int32_t>(fresh->sampling_plan.token_ids), (std::vector<int32_t>{9, 10, 11}));
    EXPECT_EQ(executor.token_history_lengths_.at(101), 3);
}

TEST_F(PPExecutorTest, FirstExecutesPrefillAndDecodeWithoutUpstreamActivations) {
    for (bool decode : {false, true}) {
        SCOPED_TRACE(decode);
        auto            params = makeStageParams(0);
        ResourceContext resources;
        resources.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(3, 16, 4, DataType::TYPE_FP16));
        ASSERT_TRUE(resources.cache_manager->init());
        PPExecutor executor(params, resources.cache_manager, false);
        auto*      wire     = attachTransport(executor);
        auto*      recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
        auto       stream   = makeStream(resources, params.model_config_, 101, {1, 2}, 1);
        stream->fakeInitKVBlock(4);
        if (decode) {
            stream->update({intTensor({7}).reshape({1, 1}), 1}, false);
        }
        stream->setPPInflight();
        ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        EXPECT_EQ(recorded->has_input, std::vector<bool>{false});
        EXPECT_EQ(recorded->has_output, std::vector<bool>{true});
        EXPECT_EQ(recorded->inputs[0].sequence_lengths.numel(), decode ? 1 : 0);
        EXPECT_FALSE(recorded->inputs[0].is_target_verify);
        ASSERT_EQ(wire->sent_tensors.size(), 5u);
        const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
        EXPECT_EQ(tensorToVector<int32_t>(plan.sampling_plan.token_ids),
                  decode ? (std::vector<int32_t>{1, 2, 7}) : (std::vector<int32_t>{1, 2}));
        EXPECT_EQ(executor.token_history_lengths_.at(101), stream->seqLength());
        EXPECT_TRUE(torch::equal(wire->sent_tensors.back(), recorded->hidden_buffer.narrow(1, 0, 2)));
        EXPECT_EQ(wire->receive_index.load(), 0u);
        EXPECT_TRUE(stream->isPPInflight());
        EXPECT_TRUE(executor.sampling_states_.empty());
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTest, FirstQueuedResultsOwnTheirArgumentsAcrossSlotWraparound) {
    for (int pp_size : {2, 3, 4}) {
        SCOPED_TRACE(pp_size);
        auto params                          = makeStageParams(0);
        params.model_config_.num_layers      = pp_size;
        params.parallelism_config.pp_size    = pp_size;
        params.parallelism_config.world_size = pp_size;
        params.parallelism_config.pp_stage_layer_counts.assign(pp_size, 1);
        PPExecutor                     executor(params, nullptr, false);
        auto*                          wire  = attachTransport(executor);
        auto*                          model = installModel<RecordingDraftModel>(executor);
        std::vector<GenerateStreamPtr> streams;
        std::vector<torch::Tensor>     payloads;
        const int                      batches = 3 * (pp_size + 1);
        for (int index = 0; index < batches; ++index) {
            auto stream = makeStream(ResourceContext{}, params.model_config_, 101 + index, {1, 2}, 1);
            stream->setPPInflight();
            streams.push_back(stream);
            auto result                      = makeSingleTokenResult(101 + index, 20 + index);
            result.request_outputs[0].logits = torch::ones({1, index + 1});
            payloads.push_back(pp_serialization::serializeExecutionResult(result));
            ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
        }
        for (int index = 0; index < pp_size + 1; ++index) {
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        }
        /** Withheld replies expose any dependence of slot reuse on result reception. */
        EXPECT_EQ(model->inputs.size(), batches);
        EXPECT_EQ(wire->receive_index.load(), 0u);
        for (const auto& stream : streams) {
            EXPECT_TRUE(stream->isPPInflight());
            EXPECT_EQ(stream->seqLength(), 2);
        }
        for (const auto& payload : payloads) {
            wire->enqueueObject(payload);
        }
        executor.drainPendingResults();
        EXPECT_EQ(wire->receive_index.load(), 2u * batches);
        for (int index = 0; index < batches; ++index) {
            EXPECT_FALSE(streams[index]->isPPInflight());
            EXPECT_EQ(streams[index]->completeTokenIdsVec(0), (std::vector<int>{1, 2, 20 + index}));
        }
        ASSERT_TRUE(executor.finish().ok());
        EXPECT_FALSE(executor.result_recv_thread_.joinable());
        expectSlotsDrained(executor);
    }
}

TEST_F(PPExecutorTest, FirstCancelledAndTimedOutBatchesStillConsumeTheirResult) {
    for (auto code : {ErrorCode::CANCELLED, ErrorCode::GENERATE_TIMEOUT}) {
        SCOPED_TRACE(static_cast<int>(code));
        auto       params = makeStageParams(0);
        PPExecutor executor(params, nullptr, false);
        auto*      wire = attachTransport(executor);
        executor.setModel(std::make_unique<RecordingDraftModel>());
        auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
        stream->setPPInflight();
        ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
        stream->reportError(code, "ended while in flight");
        wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 20)));
        executor.drainPendingResults();
        EXPECT_EQ(wire->receive_index.load(), 2u);
        EXPECT_FALSE(stream->isPPInflight());
        EXPECT_EQ(stream->statusInfo().code(), code);
        EXPECT_EQ(stream->seqLength(), 2);
    }
}

TEST_F(PPExecutorTest, FirstShutdownDrainsOnlyPreviouslySubmittedBatches) {
    for (int pp_size : {2, 3, 4}) {
        /** Dense, mixed and fake-only histories exercise results separated by skip_run slots. */
        for (int pattern : {0, 1, 2}) {
            for (int rounds = 0; rounds <= 2 * (pp_size + 1); ++rounds) {
                SCOPED_TRACE(testing::Message()
                             << "pp=" << pp_size << ", pattern=" << pattern << ", rounds=" << rounds);
                auto params                          = makeStageParams(0);
                params.model_config_.num_layers      = pp_size;
                params.parallelism_config.pp_size    = pp_size;
                params.parallelism_config.world_size = pp_size;
                params.parallelism_config.pp_stage_layer_counts.assign(pp_size, 1);
                ResourceContext resources;
                resources.cache_manager = std::make_shared<KVCacheManager>(
                    test::makeSimpleMhaCacheConfig(pp_size, 16, 4, DataType::TYPE_FP16));
                ASSERT_TRUE(resources.cache_manager->init());
                PPExecutor executor(params, resources.cache_manager, false);
                auto*      wire     = attachTransport(executor);
                auto*      recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
                std::vector<GenerateStreamPtr> streams;
                std::vector<int32_t>           expected_tokens;
                std::vector<torch::Tensor>     pending_results;
                for (int round = 0; round < rounds; ++round) {
                    ScheduleOutput schedule;
                    const bool     empty = pattern == 1 && round % 4 == 1;
                    const bool     fake  = pattern == 2 || (pattern == 1 && round % 4 == 2);
                    if (!empty) {
                        PPExecutionResult result;
                        if (fake) {
                            schedule.streams = {makeFakeStream(params, resources)};
                        } else {
                            auto stream = makeStream(resources, params.model_config_, 101 + round, {1, 2}, 1);
                            stream->fakeInitKVBlock(4);
                            stream->setPPInflight();
                            schedule.streams = {stream};
                            streams.push_back(stream);
                            expected_tokens.push_back(20 + round);
                            result = makeSingleTokenResult(101 + round, 20 + round);
                        }
                        pending_results.push_back(pp_serialization::serializeExecutionResult(result));
                    }
                    ASSERT_TRUE(executor.process(schedule).ok());
                    EXPECT_FALSE(executor.stopped_);
                }

                /** stop() can cancel streams before their results arrive; matching receives are still required. */
                for (size_t i = 0; i < streams.size(); ++i) {
                    if (i % 2 == 0 && streams[i]->isPPInflight()) {
                        streams[i]->reportError(ErrorCode::CANCELLED, "cancelled before shutdown drain");
                    }
                }
                const auto sends    = wire->sent_tensors.size();
                const auto forwards = recorded->inputs.size();
                const auto slot     = executor.current_slot_;
                /** Withhold replies until shutdown starts to verify that finish() drains pending results. */
                wire->on_send = [&](const torch::Tensor&) {
                    for (const auto& payload : pending_results) {
                        wire->enqueueObject(payload);
                    }
                    pending_results.clear();
                };
                ASSERT_TRUE(executor.finish().ok());
                EXPECT_TRUE(executor.token_history_lengths_.empty());
                EXPECT_TRUE(executor.stopped_);
                /** The terminal plan produces no result; only previously submitted batches are received. */
                EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
                ASSERT_EQ(wire->sent_tensors.size(), sends + 2);
                const auto terminal = pp_serialization::deserializePlan(wire->sent_tensors[sends + 1]);
                EXPECT_TRUE(terminal.model_input.shutdown);
                EXPECT_TRUE(terminal.model_input.skip_run);
                EXPECT_FALSE(terminal.model_input.is_fake_stream);
                EXPECT_EQ(recorded->inputs.size(), forwards);
                EXPECT_EQ(executor.current_slot_, (slot + 1) % executor.slots_.size());
                const auto stopped_slot = executor.current_slot_;
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                EXPECT_EQ(executor.current_slot_, stopped_slot);
                EXPECT_EQ(wire->sent_tensors.size(), sends + 2);
                EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
                for (size_t i = 0; i < streams.size(); ++i) {
                    EXPECT_FALSE(streams[i]->isPPInflight());
                    if (streams[i]->statusInfo().code() == ErrorCode::CANCELLED) {
                        EXPECT_EQ(streams[i]->seqLength(), 2);
                    } else {
                        EXPECT_EQ(streams[i]->seqLength(), 3);
                        EXPECT_EQ(streams[i]->completeTokenIdsVec(0).back(), expected_tokens[i]);
                    }
                }
                expectSlotsDrained(executor);
            }
        }
    }
}

TEST_F(PPExecutorTest, FirstExplicitDrainPreservesOrderAcrossWrapsAndAllowsFurtherSubmissions) {
    for (int pp_size : {2, 3, 4}) {
        SCOPED_TRACE(pp_size);
        auto params                          = makeStageParams(0);
        params.model_config_.num_layers      = pp_size;
        params.parallelism_config.pp_size    = pp_size;
        params.parallelism_config.world_size = pp_size;
        params.parallelism_config.pp_stage_layer_counts.assign(pp_size, 1);
        ResourceContext resources;
        resources.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(pp_size, 16, 4, DataType::TYPE_FP16));
        ASSERT_TRUE(resources.cache_manager->init());
        PPExecutor executor(params, resources.cache_manager, false);
        auto*      wire = attachTransport(executor);
        executor.setModel(std::make_unique<RecordingStageModel>(params.parallelism_config));
        std::vector<GenerateStreamPtr> streams;
        std::vector<int32_t>           expected_tokens;

        auto submit = [&](int round, int kind, bool synchronous) {
            ScheduleOutput schedule;
            if (kind != 0) {
                PPExecutionResult result;
                if (kind == 1) {
                    schedule.streams = {makeFakeStream(params, resources)};
                } else {
                    auto stream = makeStream(resources, params.model_config_, 101 + round, {1, 2}, 1);
                    stream->fakeInitKVBlock(4);
                    stream->setPPInflight();
                    schedule.streams = {stream};
                    streams.push_back(stream);
                    expected_tokens.push_back(20 + round);
                    result = makeSingleTokenResult(101 + round, 20 + round);
                }
                wire->enqueueObject(pp_serialization::serializeExecutionResult(result));
            } else {
                schedule.finished_request_ids = {100 + round};
            }
            const auto sends = wire->sent_tensors.size();
            const auto slot  = executor.current_slot_;
            ASSERT_TRUE(executor.process(schedule).ok());
            if (synchronous) {
                executor.drainPendingResults();
            }
            /** Waiting never submits pump plans or advances the ring beyond the single submitted plan. */
            EXPECT_EQ(wire->sent_tensors.size() - sends, kind == 0 ? 2u : 5u);
            EXPECT_EQ(executor.current_slot_, (slot + 1) % executor.slots_.size());
            if (synchronous) {
                EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
                /** Waiting for results does not retire the new slot's asynchronous sends. */
                EXPECT_FALSE(executor.slots_[slot].plan_sends.empty());
                for (const auto& stream : streams) {
                    EXPECT_FALSE(stream->isPPInflight());
                }
            }
        };

        const int rounds = 4 * (pp_size + 1);
        for (int round = 0; round < rounds; ++round) {
            submit(round, round % 3, round % (pp_size + 1) == pp_size - 1);
        }
        submit(rounds, 2, true);
        /** Draining leaves the result thread running to handle subsequent batches. */
        for (int round = 0; round < pp_size; ++round) {
            submit(rounds + 1 + round, 2, false);
        }
        ASSERT_TRUE(executor.finish().ok());
        EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
        for (size_t i = 0; i < streams.size(); ++i) {
            EXPECT_FALSE(streams[i]->isPPInflight());
            EXPECT_EQ(streams[i]->completeTokenIdsVec(0), (std::vector<int>{1, 2, expected_tokens[i]}));
        }
    }
}

TEST_F(PPExecutorTest, DownstreamFinishProcessesOutstandingPlansUntilShutdown) {
    for (int stage : {1, 2}) {
        SCOPED_TRACE(stage);
        auto       params = makeStageParams(stage);
        PPExecutor executor(params, nullptr, false);
        auto*      wire     = attachTransport(executor);
        auto*      recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
        enqueuePlan(*wire, makePlan(params));
        PPExecutionPlan cleanup;
        cleanup.model_input.skip_run = true;
        cleanup.finished_request_ids = {101, 202};
        enqueuePlan(*wire, cleanup);
        enqueuePlan(*wire, makeShutdownPlan());

        /** Local stop can arrive before the upstream terminal plan. finish must still forward outstanding work. */
        ASSERT_TRUE(executor.finish().ok());
        EXPECT_TRUE(executor.stopped_);
        EXPECT_EQ(recorded->inputs.size(), 1u);
        EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
        EXPECT_TRUE(executor.sampling_states_.empty());
        if (stage == 1) {
            ASSERT_EQ(wire->sent_tensors.size(), 9u);
            EXPECT_FALSE(pp_serialization::deserializePlan(wire->sent_tensors[1]).model_input.shutdown);
            const auto forwarded_cleanup = pp_serialization::deserializePlan(wire->sent_tensors[6]);
            EXPECT_EQ(forwarded_cleanup.finished_request_ids, cleanup.finished_request_ids);
            EXPECT_FALSE(forwarded_cleanup.model_input.shutdown);
            EXPECT_TRUE(pp_serialization::deserializePlan(wire->sent_tensors[8]).model_input.shutdown);
        } else {
            ASSERT_EQ(wire->sent_tensors.size(), 2u);
            EXPECT_EQ(tensorToVector<int64_t>(lastResult(*wire).request_ids), (std::vector<int64_t>{101, 202}));
        }
        expectSlotsDrained(executor);
        const auto slot  = executor.current_slot_;
        const auto sends = wire->sent_tensors.size();
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        EXPECT_EQ(executor.current_slot_, slot);
        EXPECT_EQ(recorded->inputs.size(), 1u);
        EXPECT_EQ(wire->sent_tensors.size(), sends);
        EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
    }
}

TEST_F(PPExecutorTest, FirstResultReceiveRunsOnBackgroundAfterProfileFinish) {
    auto       params = makeStageParams(0);
    PPExecutor executor(params, nullptr, false);
    auto*      wire = attachTransport(executor);
    installModel<RecordingDraftModel>(executor);
    auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
    stream->setPPInflight();
    const auto         main_thread = std::this_thread::get_id();
    std::atomic<bool>  profile_finished{false};
    std::promise<void> receiving;
    auto               receive_started = receiving.get_future();
    std::atomic<bool>  first_receive{true};
    executor.profile_step_finish_ = [&] { profile_finished.store(true); };
    wire->on_receive              = [&](const torch::Tensor&) {
        EXPECT_NE(std::this_thread::get_id(), main_thread);
        EXPECT_TRUE(profile_finished.load());
        if (first_receive.exchange(false)) {
            receiving.set_value();
        }
    };
    ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    const auto started = receive_started.wait_for(std::chrono::seconds(10));
    EXPECT_EQ(started, std::future_status::ready);
    EXPECT_TRUE(stream->isPPInflight());
    /** The receiver is blocked without a length. Empty foreground steps still run. */
    EXPECT_TRUE(executor.process(ScheduleOutput{}).ok());
    auto drained = std::async(std::launch::async, [&] { executor.drainPendingResults(); });
    EXPECT_EQ(drained.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 17)));
    drained.get();
    EXPECT_FALSE(stream->isPPInflight());
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2, 17}));
    EXPECT_EQ(wire->receive_index.load(), 2u);
    EXPECT_TRUE(std::all_of(wire->sent_groups.begin(), wire->sent_groups.end(), [](const std::string& name) {
        return name == kPPDeviceGroupName || name == kPPCpuGroupName;
    }));
}

TEST_F(PPExecutorTest, FirstQueuedTaskKeepsStreamAliveUntilProcessingCompletes) {
    auto       params = makeStageParams(0);
    PPExecutor executor(params, nullptr, false);
    auto*      wire = attachTransport(executor);
    installModel<RecordingDraftModel>(executor);
    auto                          stream      = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
    std::weak_ptr<GenerateStream> weak_stream = stream;
    stream->setPPInflight();
    EXPECT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    stream.reset();
    EXPECT_FALSE(weak_stream.expired());
    wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 17)));
    executor.drainPendingResults();
    EXPECT_TRUE(weak_stream.expired());
}

TEST_F(PPExecutorTest, FirstEnginePauseWaitsForResultAfterRestart) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());

    auto  params   = makeStageParams(0);
    auto  executor = std::make_unique<PPExecutor>(params, nullptr, false);
    auto* pp       = executor.get();
    auto* wire     = attachTransport(*pp);
    installModel<RecordingDraftModel>(*pp);
    engine->parallelism_config = params.parallelism_config;
    engine->executor_          = std::move(executor);
    engine->initScheduler();
    ASSERT_TRUE(engine->scheduler_->stop().ok());

    auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
    stream->setPPInflight();
    std::promise<void>  receiving;
    auto                receive_started = receiving.get_future();
    std::atomic<bool>   first_receive{true};
    std::atomic<size_t> send_count{0};
    std::atomic<bool>   observe_resume{false};
    std::atomic<bool>   submitted_before_result{false};
    wire->on_receive = [&](const torch::Tensor&) {
        if (first_receive.exchange(false)) {
            receiving.set_value();
        }
    };
    wire->on_send = [&](const torch::Tensor&) {
        ++send_count;
        if (observe_resume.load() && stream->isPPInflight()) {
            submitted_before_result = true;
        }
    };
    const auto result_payload = pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 17));
    EXPECT_TRUE(pp->process(ScheduleOutput{{stream}}).ok());
    EXPECT_EQ(receive_started.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    const auto sends_before_pause = send_count.load();
    observe_resume                = true;

    engine->pause();
    std::promise<void> stepping;
    auto               step_started = stepping.get_future();
    auto               step         = std::async(std::launch::async, [&] {
        cuda_graph::setDevice(static_cast<int>(params.parallelism_config.local_rank));
        c10::InferenceMode inference_guard(true);
        stepping.set_value();
        return engine->pp_step();
    });
    EXPECT_EQ(step_started.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_EQ(step.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    EXPECT_EQ(send_count.load(), sends_before_pause);

    /** An early restart must not admit the next plan while the previous result is still withheld. */
    engine->restart();
    EXPECT_EQ(step.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    EXPECT_EQ(send_count.load(), sends_before_pause);
    EXPECT_TRUE(stream->isPPInflight());

    /** Failed ordering assertions must not strand the result thread or the step future. */
    wire->enqueueObject(result_payload);
    EXPECT_EQ(step.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_TRUE(step.get().ok());
    pp->drainPendingResults();
    EXPECT_FALSE(submitted_before_result.load());
    EXPECT_FALSE(stream->isPPInflight());
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2, 17}));
    EXPECT_EQ(send_count.load(), sends_before_pause + 2);
    const auto resumed_plan = pp_serialization::deserializePlan(wire->sent_tensors.at(sends_before_pause + 1));
    EXPECT_TRUE(resumed_plan.model_input.skip_run);
    EXPECT_FALSE(resumed_plan.model_input.shutdown);

    EXPECT_TRUE(pp->finish().ok());
    engine->executor_.reset();
}

TEST_F(PPExecutorTest, FirstEngineSystemPromptsDrainAndRetireBeforeRequestIdReuse) {
    CustomConfig config;
    config.reuse_cache = true;
    auto engine        = createMockEngine(config);
    ASSERT_TRUE(engine->stop().ok());

    auto params                                     = makeStageParams(0);
    params.model_config_                            = engine->model_config_;
    params.kv_cache_config                          = engine->kv_cache_config;
    params.parallelism_config.pp_size               = 2;
    params.parallelism_config.world_size            = 2;
    params.parallelism_config.pp_stage_layer_counts = {1, 1};
    auto  executor             = std::make_unique<PPExecutor>(params, engine->resourceContext().cache_manager, false);
    auto* pp                   = executor.get();
    auto* wire                 = attachTransport(*pp);
    auto* model                = installModel<RecordingStageModel>(*pp, params.parallelism_config);
    engine->parallelism_config = params.parallelism_config;
    engine->executor_          = std::move(executor);
    engine->kv_cache_config.multi_task_prompt_tokens = {{"first", {1, 2, 3}}, {"second", {4, 5, 6, 7}}};

    std::vector<PPExecutionPlan> plans;
    std::vector<size_t>          cleanup_payload_offsets;
    std::atomic<size_t>          forward_count{0};
    model->on_forward = [&] {
        plans.push_back(pp_serialization::deserializePlan(wire->sent_tensors.back()));
        ++forward_count;
    };
    pp->profile_step_finish_ = [&] {
        /** A control-only cleanup must be the next plan after each prefix's activation sends. */
        cleanup_payload_offsets.push_back(wire->sent_tensors.size() + 1);
    };
    std::vector<std::promise<void>> receiving(2);
    auto                            first_receiving  = receiving[0].get_future();
    auto                            second_receiving = receiving[1].get_future();
    size_t                          receive_count    = 0;
    wire->on_receive                                 = [&](const torch::Tensor& tensor) {
        if (tensor.scalar_type() == torch::kInt64 && receive_count < receiving.size()) {
            receiving[receive_count++].set_value();
        }
    };

    auto build = std::async(std::launch::async, [&] {
        cuda_graph::setDevice(static_cast<int>(params.parallelism_config.local_rank));
        return engine->initSystemPrompt();
    });
    /** Withhold each tail result: resident prompt initialization must not finish early.
     * Always supply both results, even after failed expectations, so teardown can drain. */
    size_t expected_forwards = 0;
    for (auto* receiving_result : {&first_receiving, &second_receiving}) {
        EXPECT_EQ(receiving_result->wait_for(std::chrono::seconds(10)), std::future_status::ready);
        EXPECT_EQ(build.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
        EXPECT_EQ(forward_count.load(), ++expected_forwards);
        wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(0, 17)));
    }
    EXPECT_EQ(build.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    const auto status = build.get();
    pp->drainPendingResults();
    EXPECT_TRUE(pp->token_history_lengths_.empty());
    EXPECT_TRUE(pp->finish().ok());
    const auto sent_tensors = wire->sent_tensors;
    engine->executor_.reset();

    ASSERT_TRUE(status.ok()) << status;
    ASSERT_EQ(plans.size(), 2u);
    ASSERT_EQ(cleanup_payload_offsets.size(), 2u);
    ASSERT_NE(engine->resourceContext().system_prompt, nullptr);
    size_t index = 0;
    for (const auto& [task_id, tokens] : engine->kv_cache_config.multi_task_prompt_tokens) {
        const auto& plan = plans[index];
        EXPECT_EQ(tensorToVector<int64_t>(plan.sampling_plan.request_ids), (std::vector<int64_t>{0}));
        EXPECT_EQ(tensorToVector<int32_t>(plan.sampling_plan.token_ids), tokens);
        ASSERT_LT(cleanup_payload_offsets[index], sent_tensors.size());
        const auto cleanup = pp_serialization::deserializePlan(sent_tensors[cleanup_payload_offsets[index++]]);
        EXPECT_TRUE(cleanup.model_input.skip_run);
        EXPECT_FALSE(cleanup.model_input.shutdown);
        EXPECT_EQ(cleanup.finished_request_ids, (std::vector<RequestId>{0}));

        GenerateConfig query_config;
        query_config.task_id = task_id;
        const auto prompt    = engine->resourceContext().system_prompt->getPromptParams(query_config);
        EXPECT_EQ(prompt.prompt_tokens, tokens);
        ASSERT_FALSE(prompt.group_block_ids.at("full").empty());

        auto query_tokens = tokens;
        query_tokens.push_back(8);
        auto stream = makeStream(engine->resourceContext(), engine->model_config_, 42, query_tokens, 1);
        ASSERT_TRUE(stream->initKVBlock().ok());
        ASSERT_TRUE(stream->streamCacheResource().waitForAllocatorLoad().ok());
        const auto reused_blocks = tokens.size() / config.tokens_per_block;
        EXPECT_EQ(stream->reuseLength(), reused_blocks * config.tokens_per_block);
        const auto& blocks = stream->kvCacheMutable().blocks(0, "full");
        ASSERT_GE(blocks.size(), reused_blocks);
        ASSERT_GE(prompt.group_block_ids.at("full").size(), reused_blocks);
        EXPECT_TRUE(
            std::equal(blocks.begin(), blocks.begin() + reused_blocks, prompt.group_block_ids.at("full").begin()));
    }
}

/** First: PD handoff, request validation and TP ownership. */
TEST_F(PPExecutorTest, FirstPdDecodeUsesPreparedCandidatesWithoutOverwritingThem) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        SCOPED_TRACE(type);
        auto params                    = makeStageParams(0, type);
        params.pd_sep_config.role_type = RoleType::DECODE;
        ResourceContext resources;
        resources.role_type = RoleType::DECODE;
        resources.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(3, 16, 4, DataType::TYPE_FP16));
        ASSERT_TRUE(resources.cache_manager->init());
        PPExecutor executor(params, resources.cache_manager, false);
        auto*      wire     = attachTransport(executor);
        auto*      recorded = installModel<RecordingDraftModel>(executor);
        auto       stream   = makeStream(resources, params.model_config_, 101, {1, 2}, 1);
        stream->fakeInitKVBlock(4);
        stream->update({intTensor({7}).reshape({1, 1}), 1}, false);
        stream->initSpeculativeHandoffPositions();
        auto buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
        buffer->propose_step = 3;
        buffer->tokens       = intTensor({7, type == SP_TYPE_DSPARK ? 0 : 11, 0, 0}).reshape({1, 4});
        stream->setSPOutputBuffer(buffer);
        stream->setProposeToken(tensorToVector<int32_t>(buffer->tokens));
        const auto before = buffer->tokens.clone();
        stream->setPPInflight();
        ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        EXPECT_TRUE(recorded->inputs[0].is_target_verify);
        EXPECT_TRUE(torch::equal(recorded->inputs[0].combo_tokens.cpu(), before.flatten()));
        EXPECT_EQ(stream->getSPOutputBuffer(), buffer);
        EXPECT_TRUE(torch::equal(buffer->tokens, before));
        EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2, 7}));
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTest, FirstAdmissionRejectsBeamSearchBeforeForward) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP}) {
        SCOPED_TRACE(type);
        auto                           params = makeStageParams(0, type);
        PPExecutor                     executor(params, nullptr, false);
        auto*                          wire     = attachTransport(executor);
        auto*                          recorded = installModel<RecordingDraftModel>(executor);
        std::vector<GenerateStreamPtr> rejected;
        for (bool variable : {false, true}) {
            GenerateConfig config;
            config.max_new_tokens = 20;
            if (variable) {
                config.variable_num_beams = {1, 2};
            } else {
                config.num_beams = 2;
            }
            auto stream = makeStream(ResourceContext{}, params.model_config_, variable ? 202 : 101, {1, 2}, config);
            stream->setPPInflight();
            rejected.push_back(stream);
        }
        auto healthy = makeStream(ResourceContext{}, params.model_config_, 303, {3, 4}, 1);
        healthy->setPPInflight();

        ScheduleOutput schedule{{rejected[0], rejected[1], healthy}};
        PPExecutor::validateAndFilterStreams(schedule.streams, type);
        ASSERT_TRUE(executor.process(schedule).ok());

        for (const auto& stream : rejected) {
            EXPECT_TRUE(stream->hasError());
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_NE(stream->statusInfo().ToString().find("beam search"), std::string::npos);
            EXPECT_FALSE(stream->isPPInflight());
            EXPECT_FALSE(stream->getSPOutputBuffer());
        }
        EXPECT_FALSE(healthy->hasError());
        EXPECT_TRUE(healthy->isPPInflight());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
        EXPECT_EQ(tensorToVector<int64_t>(plan.sampling_plan.request_ids), std::vector<int64_t>{303});
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTest, FirstAdmissionRejectsLossWithoutDiscardingHealthyRequests) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        SCOPED_TRACE(type);
        auto                         params = makeStageParams(0, type);
        PPExecutor                   executor(params, nullptr, false);
        auto*                        wire     = attachTransport(executor);
        auto*                        recorded = installModel<RecordingDraftModel>(executor);
        std::list<GenerateStreamPtr> streams;
        for (int loss_mode : {1, 2}) {
            GenerateConfig config;
            config.max_new_tokens = 20;
            config.calculate_loss = loss_mode;
            auto stream = makeStream(ResourceContext{}, params.model_config_, 100 + loss_mode, {1, 2}, config);
            stream->setPPInflight();
            streams.push_back(stream);
        }
        auto healthy = makeStream(ResourceContext{}, params.model_config_, 202, {3, 4}, 1);
        healthy->setPPInflight();
        streams.push_back(healthy);

        ScheduleOutput schedule{streams};
        PPExecutor::validateAndFilterStreams(schedule.streams, type);
        ASSERT_TRUE(executor.process(schedule).ok());

        for (const auto& stream : streams) {
            if (stream == healthy) {
                continue;
            }
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_NE(stream->statusInfo().ToString().find("calculate_loss"), std::string::npos);
            EXPECT_FALSE(stream->isPPInflight());
            EXPECT_FALSE(stream->getSPOutputBuffer());
        }
        EXPECT_FALSE(healthy->hasError());
        EXPECT_TRUE(healthy->isPPInflight());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
        EXPECT_EQ(tensorToVector<int64_t>(plan.sampling_plan.request_ids), std::vector<int64_t>{202});
        EXPECT_FALSE(plan.output_config.calculate_loss);
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTest, FirstAdmissionRejectsAllProbsWithSpeculation) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (bool all_failed : {false, true}) {
            SCOPED_TRACE(testing::Message() << "type=" << type << ", all_failed=" << all_failed);
            auto                           params = makeStageParams(0, type);
            PPExecutor                     executor(params, nullptr, false);
            auto*                          wire     = attachTransport(executor);
            auto*                          recorded = installModel<RecordingDraftModel>(executor);
            std::list<GenerateStreamPtr>   streams;
            std::vector<GenerateStreamPtr> rejected;
            for (auto mode : {ReturnAllProbsMode::DEFAULT, ReturnAllProbsMode::ORIGINAL}) {
                GenerateConfig config;
                config.max_new_tokens   = 20;
                config.return_all_probs = mode;
                auto stream =
                    makeStream(ResourceContext{}, params.model_config_, 100 + static_cast<int>(mode), {1, 2}, config);
                stream->setPPInflight();
                streams.push_back(stream);
                rejected.push_back(stream);
            }
            auto healthy = makeStream(ResourceContext{}, params.model_config_, 303, {3, 4}, 1);
            /** Internal verification may request probabilities without asking to return them to the client. */
            healthy->setReturnAllProbs(ReturnAllProbsMode::DEFAULT);
            if (!all_failed) {
                healthy->setPPInflight();
                streams.push_back(healthy);
            }

            ScheduleOutput schedule{streams};
            PPExecutor::validateAndFilterStreams(schedule.streams, type);
            ASSERT_TRUE(executor.process(schedule).ok());

            for (const auto& stream : rejected) {
                EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
                EXPECT_NE(stream->statusInfo().ToString().find("return_all_probs"), std::string::npos);
                EXPECT_FALSE(stream->isPPInflight());
                EXPECT_FALSE(stream->getSPOutputBuffer());
            }
            EXPECT_EQ(recorded->inputs.size(), all_failed ? 0u : 1u);
            const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
            EXPECT_EQ(plan.model_input.skip_run, all_failed);
            if (!all_failed) {
                EXPECT_FALSE(healthy->hasError());
                EXPECT_TRUE(healthy->isPPInflight());
                EXPECT_NE(healthy->getSPOutputBuffer(), nullptr);
                EXPECT_EQ(tensorToVector<int64_t>(plan.sampling_plan.request_ids), std::vector<int64_t>{303});
            }
            completeFirstStage(executor, *wire);
            if (all_failed) {
                executor.drainPendingResults();
                EXPECT_EQ(wire->receive_index.load(), 0u);
            }
        }
    }
}

TEST_F(PPExecutorTest, FirstAdmissionReturnsAllProbsWithoutSpeculation) {
    for (auto mode : {ReturnAllProbsMode::DEFAULT, ReturnAllProbsMode::ORIGINAL}) {
        SCOPED_TRACE(static_cast<int>(mode));
        auto           params = makeStageParams(0);
        PPExecutor     executor(params, nullptr, false);
        auto*          wire     = attachTransport(executor);
        auto*          recorded = installModel<RecordingDraftModel>(executor);
        GenerateConfig config;
        config.max_new_tokens   = 20;
        config.is_streaming     = true;
        config.return_all_probs = mode;
        auto stream             = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, config);
        stream->setPPInflight();
        auto result                         = makeSingleTokenResult(101, 17);
        result.request_outputs[0].all_probs = torch::full({1, 64}, 1.0f / 64, torch::kFloat32);
        wire->enqueueObject(pp_serialization::serializeExecutionResult(result));

        ScheduleOutput schedule{{stream}};
        PPExecutor::validateAndFilterStreams(schedule.streams, params.sp_config.type);
        ASSERT_TRUE(executor.process(schedule).ok());
        executor.drainPendingResults();

        EXPECT_FALSE(stream->hasError());
        EXPECT_FALSE(stream->isPPInflight());
        EXPECT_EQ(recorded->inputs.size(), 1u);
        EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2, 17}));
        const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
        EXPECT_EQ(plan.output_config.return_all_probs, mode);
        auto output = stream->nextOutput(1);
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs.size(), 1u);
        const auto& all_probs = output.value().generate_outputs[0].aux_info.all_probs;
        ASSERT_TRUE(all_probs.has_value());
        EXPECT_TRUE(torch::equal(all_probs.value(), result.request_outputs[0].all_probs));
    }
}

TEST_F(PPExecutorTest, FirstAdmissionAllowsOptionalOutputsOnlyWithoutSpeculation) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (bool prompt_logits : {false, true}) {
            SCOPED_TRACE(testing::Message() << "type=" << type << ", prompt_logits=" << prompt_logits);
            auto           params = makeStageParams(0, type);
            PPExecutor     executor(params, nullptr, false);
            auto*          wire     = attachTransport(executor);
            auto*          recorded = installModel<RecordingDraftModel>(executor);
            GenerateConfig config;
            config.max_new_tokens       = 20;
            config.return_prompt_logits = prompt_logits;
            config.return_softmax_probs = !prompt_logits;
            auto stream                 = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, config);
            stream->setPPInflight();

            ScheduleOutput schedule{{stream}};
            PPExecutor::validateAndFilterStreams(schedule.streams, type);
            ASSERT_TRUE(executor.process(schedule).ok());

            const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
            if (type == SP_TYPE_NONE) {
                EXPECT_FALSE(stream->hasError());
                EXPECT_TRUE(stream->isPPInflight());
                EXPECT_FALSE(plan.model_input.skip_run);
                EXPECT_EQ(recorded->inputs.size(), 1u);
                EXPECT_EQ(plan.output_config.return_softmax_probs, !prompt_logits);
                ASSERT_EQ(plan.output_config.requests.size(), 1u);
                EXPECT_EQ(plan.output_config.requests[0].prompt_logits.enabled, prompt_logits);
            } else {
                EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
                EXPECT_NE(stream->statusInfo().ToString().find(prompt_logits ? "return_prompt_logits" :
                                                                               "return_softmax_probs"),
                          std::string::npos);
                EXPECT_FALSE(stream->isPPInflight());
                EXPECT_FALSE(stream->getSPOutputBuffer());
                EXPECT_TRUE(plan.model_input.skip_run);
                EXPECT_TRUE(recorded->inputs.empty());
                executor.drainPendingResults();
                EXPECT_EQ(wire->receive_index.load(), 0u);
            }
            completeFirstStage(executor, *wire);
        }
    }
}

TEST_F(PPExecutorTest, FirstAdmissionRejectsTiledSamplingWithSpeculation) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        SCOPED_TRACE(type);
        auto       params = makeStageParams(0, type);
        PPExecutor executor(params, nullptr, false);
        auto*      wire     = attachTransport(executor);
        auto*      recorded = installModel<RecordingDraftModel>(executor);
        auto       stream   = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 2);
        stream->setPPInflight();

        ScheduleOutput schedule{{stream}};
        PPExecutor::validateAndFilterStreams(schedule.streams, type);
        ASSERT_TRUE(executor.process(schedule).ok());

        const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
        if (type != SP_TYPE_NONE) {
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_NE(stream->statusInfo().ToString().find(
                          type == SP_TYPE_DSPARK ? "num_return_sequences > 1" : "incompatible with logits processor"),
                      std::string::npos);
            EXPECT_FALSE(stream->isPPInflight());
            EXPECT_FALSE(stream->getSPOutputBuffer());
            EXPECT_TRUE(plan.model_input.skip_run);
            EXPECT_TRUE(recorded->inputs.empty());
        } else {
            EXPECT_FALSE(stream->hasError());
            EXPECT_TRUE(stream->isPPInflight());
            EXPECT_EQ(recorded->inputs.size(), 1u);
            EXPECT_FALSE(plan.model_input.skip_run);
            EXPECT_EQ(plan.sampling_plan.num_return_sequences, std::vector<int32_t>{2});
        }
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTest, FirstDecodeRequiresValidProposalStateBeforeSendingAPlan) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (bool missing : {false, true}) {
            SCOPED_TRACE(testing::Message() << "type=" << type << ", missing=" << missing);
            auto       params = makeStageParams(0, type);
            PPExecutor executor(params, nullptr, false);
            auto*      wire     = attachTransport(executor);
            auto*      recorded = installModel<RecordingDraftModel>(executor);
            auto       stream   = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
            stream->setIsContextStream(false);
            stream->setPPInflight();
            if (!missing) {
                auto buffer = std::make_shared<SpeculativeExecutorStreamOutput>();
                /** K=3 requires an anchor plus three draft tokens; this buffer is one token short. */
                buffer->tokens = intTensor({7, 11, 12});
                stream->setSPOutputBuffer(buffer);
            }
            try {
                (void)executor.process(ScheduleOutput{{stream}});
                FAIL() << "decode accepted invalid proposal state";
            } catch (const std::runtime_error& error) {
                EXPECT_NE(
                    std::string(error.what()).find(missing ? "requires proposal tokens" : "token buffer must contain"),
                    std::string::npos)
                    << error.what();
            }
            EXPECT_FALSE(stream->hasError());
            EXPECT_TRUE(recorded->inputs.empty());
            EXPECT_TRUE(wire->sent_tensors.empty());
        }
    }
}

TEST_F(PPExecutorTest, FirstSpAdmissionFiltersUnsupportedRequestsBeforeForward) {
    for (bool all_failed : {false, true}) {
        SCOPED_TRACE(all_failed);
        auto       params = makeStageParams(0, SP_TYPE_MTP);
        PPExecutor executor(params, nullptr, false);
        auto*      wire                           = attachTransport(executor);
        auto*      recorded                       = installModel<RecordingDraftModel>(executor);
        auto       failed                         = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
        auto       healthy                        = makeStream(ResourceContext{}, params.model_config_, 202, {3, 4}, 1);
        auto       unsupported                    = std::make_shared<RecordingLogitsProcessor>();
        unsupported->mtp_supported                = false;
        failed->sampling_state_.logits_processors = {unsupported};
        if (all_failed) {
            healthy->sampling_state_.logits_processors = {unsupported};
        }
        for (auto stream : {failed, healthy}) {
            stream->setPPInflight();
        }
        ScheduleOutput schedule{{failed, healthy}};
        PPExecutor::validateAndFilterStreams(schedule.streams, params.sp_config.type);
        ASSERT_TRUE(executor.process(schedule).ok());
        if (all_failed) {
            executor.drainPendingResults();
        }
        EXPECT_TRUE(failed->hasError());
        EXPECT_FALSE(failed->isPPInflight());
        EXPECT_EQ(healthy->hasError(), all_failed);
        EXPECT_EQ(healthy->isPPInflight(), !all_failed);
        EXPECT_EQ(recorded->inputs.size(), all_failed ? 0u : 1u);
        const auto sent_plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
        EXPECT_EQ(sent_plan.model_input.skip_run, all_failed);
        EXPECT_EQ(wire->receive_index.load(), 0u);
        if (!all_failed) {
            EXPECT_EQ(tensorToVector<int64_t>(sent_plan.sampling_plan.request_ids), std::vector<int64_t>{202});
            EXPECT_NE(healthy->getSPOutputBuffer(), nullptr);
        }
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTest, FirstPrefillOnlySkipsSamplingCompatibilityAndDrainsItsResult) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        SCOPED_TRACE(type);
        auto       params = makeStageParams(0, type);
        PPExecutor executor(params, nullptr, false);
        auto*      wire            = attachTransport(executor);
        auto*      model           = installModel<RecordingDraftModel>(executor);
        auto       stream          = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1, 0);
        auto       unsupported     = std::make_shared<RecordingLogitsProcessor>();
        unsupported->mtp_supported = false;
        stream->sampling_state_.logits_processors = {unsupported};
        stream->setPPInflight();
        PPExecutionResult result;
        result.request_ids       = torch::tensor({101}, torch::kInt64);
        result.new_token_ids     = torch::zeros({1, 1}, torch::kInt32);
        result.new_token_lengths = intTensor({1});
        result.request_errors.resize(1);
        result.request_outputs.resize(1);
        wire->enqueueObject(pp_serialization::serializeExecutionResult(result));

        ScheduleOutput schedule{{stream}};
        PPExecutor::validateAndFilterStreams(schedule.streams, type);
        ASSERT_TRUE(executor.process(schedule).ok());
        ASSERT_EQ(model->inputs.size(), 1u);
        EXPECT_TRUE(model->inputs[0].skip_lm_head);
        EXPECT_FALSE(model->inputs[0].capture_hidden_states);
        const auto plan = pp_serialization::deserializePlan(wire->sent_tensors.at(1));
        EXPECT_TRUE(plan.model_input.skip_lm_head);
        EXPECT_FALSE(plan.sampling_plan.token_ids.defined());
        EXPECT_FALSE(plan.sampling_plan.token_offsets.defined());
        EXPECT_TRUE(executor.token_history_lengths_.empty());
        EXPECT_FALSE(stream->getSPOutputBuffer());
        EXPECT_TRUE(stream->getProposeToken().empty());
        executor.drainPendingResults();
        EXPECT_FALSE(stream->hasError());
        EXPECT_FALSE(stream->isPPInflight());
        EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        EXPECT_TRUE(unsupported->committed_tokens.empty());
        EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2}));
        ASSERT_TRUE(executor.finish().ok());
        expectSlotsDrained(executor);
    }
}

TEST_F(PPExecutorTest, NonLastStagesRetainSpeculativeModeWithoutOwningDraftModel) {
    for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (int stage : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << " stage=" << stage);
            auto                params = makeStageParams(stage, type);
            std::vector<size_t> constructed_models;
            PPExecutor::test_model_factory = [&constructed_models](const GptModelInitParams& init_params) {
                constructed_models.push_back(init_params.model_id);
                return std::make_unique<RecordingDraftModel>();
            };

            PPExecutor executor(params, nullptr, false);

            EXPECT_EQ(constructed_models, (std::vector<size_t>{0}));
            EXPECT_TRUE(executor.sp_enabled_);
            EXPECT_TRUE(executor.batch_stream_processor_->sp_enabled_);
            EXPECT_EQ(executor.draft_model_, nullptr);
            EXPECT_EQ(executor.draft_commit_model_, nullptr);
        }
    }
}

TEST_F(PPExecutorTest, FirstBuildsFakePlansWithoutLocalProposeParameters) {
    for (const auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION, RoleType::DECODE}) {
            SCOPED_TRACE("type=" + std::to_string(type) + ", role=" + std::to_string(role));
            auto params                              = makeMtpParams(3);
            params.sp_config.type                    = type;
            params.sp_config.sp_dspark_mask_token_id = 63;
            params.pd_sep_config.role_type           = role;
            /** The first stage has no local draft model or proposer parameters. */
            auto cache_manager =
                std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
            ASSERT_TRUE(cache_manager->init());
            PPExecutor      executor(params, cache_manager, false);
            ResourceContext resources;
            resources.cache_manager = cache_manager;
            resources.role_type     = role;
            const bool decode       = role == RoleType::DECODE;
            const auto stream       = decode ?
                                          PPExecutor::createMinFakeDecodeStream(
                                        params.model_config_, params.runtime_config, resources, params.sp_config) :
                                          PPExecutor::createMinFakePrefillStream(
                                        params.model_config_, params.runtime_config, resources, params.sp_config, role);
            ASSERT_TRUE(stream->isFakeStream());
            EXPECT_EQ(stream->isContextStream(), !decode);
            const auto                   history = stream->completeTokenIdsVec(0);
            std::list<GenerateStreamPtr> streams{stream};
            executor.prepareStreams(streams);
            auto plan_status = executor.buildPlan(StreamGroups(streams), {}, false);
            ASSERT_TRUE(plan_status.ok()) << plan_status.status().ToString();
            const auto& plan = plan_status.value();
            EXPECT_TRUE(plan.model_input.is_fake_stream);
            EXPECT_FALSE(plan.sampling_plan.token_ids.defined());
            EXPECT_FALSE(plan.sampling_plan.token_offsets.defined());
            EXPECT_TRUE(executor.token_history_lengths_.empty());
            EXPECT_FALSE(plan.model_input.skip_run);
            EXPECT_EQ(plan.is_decode, decode);
            EXPECT_EQ(plan.model_input.is_target_verify, decode && type != SP_TYPE_NONE);
            const int64_t token_count = decode && type != SP_TYPE_NONE ? 4 : 1;
            EXPECT_EQ(plan.model_input.combo_tokens.numel(), token_count);
            EXPECT_EQ(stream->completeTokenIdsVec(0), history);
        }
    }
}

TEST_F(PPExecutorTpTest, ShutdownPlanStopsEveryTpRankBeforeOrDuringFinishWithoutExecution) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP}) {
        for (bool terminal_before_finish : {false, true}) {
            for (int stage : {0, 1, 2}) {
                ReplayTpBroadcast broadcasts;
                for (int rank : {0, 1}) {
                    SCOPED_TRACE(testing::Message() << "type=" << type << ", stage=" << stage << ", tp=" << rank
                                                    << ", terminal_before_finish=" << terminal_before_finish);
                    if (rank != 0) {
                        broadcasts.replay();
                    }
                    auto       params  = makeTpStageParams(stage, rank, type);
                    auto       propose = makeMtpProposeParams(params);
                    PPExecutor executor(params,
                                        nullptr,
                                        false,
                                        nullptr,
                                        nullptr,
                                        stage == 2 && type == SP_TYPE_MTP ? propose.get() : nullptr);
                    auto*      wire         = attachTransport(executor);
                    auto*      recorded     = installModel<RecordingStageModel>(executor, params.parallelism_config);
                    broadcasts.on_broadcast = [&] {
                        EXPECT_EQ(stage, 0);
                        EXPECT_EQ(wire->sent_tensors.size(), 2 * executor.current_slot_);
                    };
                    RecordingDraftModel* recorded_draft = nullptr;
                    if (stage == 2 && type == SP_TYPE_MTP) {
                        auto draft            = std::make_unique<RecordingDraftModel>();
                        recorded_draft        = draft.get();
                        executor.draft_model_ = std::move(draft);
                    }
                    if (stage == 0 && rank == 0) {
                        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                        EXPECT_FALSE(executor.stopped_);
                    } else {
                        if (stage != 0) {
                            PPExecutionPlan empty;
                            empty.model_input.skip_run = true;
                            enqueuePlan(*wire, empty, rank != 0);
                            enqueuePlan(*wire, makeShutdownPlan(), rank != 0);
                        }
                        if (terminal_before_finish) {
                            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                            EXPECT_FALSE(executor.stopped_);
                            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                            EXPECT_TRUE(executor.stopped_);
                            const auto slot = executor.current_slot_;
                            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                            EXPECT_EQ(executor.current_slot_, slot);
                        }
                    }
                    ASSERT_TRUE(executor.finish().ok());
                    EXPECT_TRUE(executor.stopped_);
                    EXPECT_TRUE(recorded->inputs.empty());
                    EXPECT_EQ(executor.current_slot_, 2u);
                    EXPECT_EQ(wire->receive_index.load(), stage == 0 ? 0u : 4u);
                    ASSERT_EQ(wire->sent_tensors.size(), stage == 2 ? 0u : 4u);
                    /** Every lane carries the terminal state without a downstream TP broadcast. */
                    if (stage != 2) {
                        EXPECT_FALSE(pp_serialization::deserializePlan(wire->sent_tensors[1]).model_input.shutdown);
                        const auto terminal = pp_serialization::deserializePlan(wire->sent_tensors[3]);
                        EXPECT_TRUE(terminal.model_input.shutdown);
                        EXPECT_TRUE(terminal.model_input.skip_run);
                        EXPECT_FALSE(terminal.model_input.is_fake_stream);
                    }
                    if (recorded_draft) {
                        EXPECT_TRUE(recorded_draft->inputs.empty());
                    }
                    EXPECT_TRUE(executor.sampling_states_.empty());
                    EXPECT_TRUE(executor.dspark_q_.empty());
                    for (const auto& batch : executor.slots_) {
                        EXPECT_TRUE(batch.plan_sends.empty());
                        EXPECT_TRUE(batch.activation_sends.empty());
                        EXPECT_TRUE(batch.execution_result_sends.empty());
                    }
                    if (rank != 0) {
                        EXPECT_EQ(broadcasts.position(), broadcasts.size());
                    }
                    if (stage != 0) {
                        EXPECT_EQ(broadcasts.size(), 0u);
                    }
                }
            }
        }
    }
}

TEST_F(PPExecutorTpTest, FirstTpPeerSendsAndExecutesSyncedInputWithoutOwningRequests) {
    ReplayTpBroadcast broadcasts;
    torch::Tensor     root_tokens;
    for (int rank : {0, 1}) {
        SCOPED_TRACE(rank);
        if (rank != 0) {
            broadcasts.replay();
        }
        auto       params = makeTpStageParams(0, rank);
        PPExecutor executor(params, nullptr, false);
        auto*      wire     = attachTransport(executor);
        auto*      recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
        wire->on_send       = [&](const torch::Tensor&) {
            if (wire->sent_tensors.size() < 2) {
                EXPECT_GT(broadcasts.position(), 0u);
                EXPECT_EQ(broadcasts.position(), broadcasts.size());
            }
        };
        ScheduleOutput schedule;
        if (rank == 0) {
            GenerateConfig config;
            config.max_new_tokens           = 20;
            config.do_sample                = false;
            config.return_all_hidden_states = true;
            schedule.streams = {makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, config)};
            schedule.streams.front()->setPPInflight();
        }
        ASSERT_TRUE(executor.process(schedule).ok());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        EXPECT_EQ(wire->receive_index.load(), 0u);
        EXPECT_EQ(wire->sent_tensors.size(), 5u);
        EXPECT_TRUE(executor.sampling_states_.empty());
        const auto sent_plan = pp_serialization::deserializePlan(wire->sent_tensors[1]);
        EXPECT_TRUE(torch::equal(sent_plan.model_input.combo_tokens, recorded->inputs[0].combo_tokens.cpu()));
        EXPECT_TRUE(torch::equal(sent_plan.model_input.input_lengths, recorded->inputs[0].input_lengths.cpu()));
        EXPECT_TRUE(sent_plan.model_input.need_all_hidden_states);
        EXPECT_FALSE(sent_plan.model_input.skip_run);
        EXPECT_FALSE(sent_plan.model_input.skip_lm_head);
        EXPECT_FALSE(sent_plan.model_input.shutdown);
        if (rank == 0) {
            root_tokens = recorded->inputs[0].combo_tokens.cpu().clone();
            EXPECT_TRUE(sent_plan.sampling_plan.request_ids.defined());
        } else {
            EXPECT_TRUE(torch::equal(recorded->inputs[0].combo_tokens.cpu(), root_tokens));
            EXPECT_EQ(broadcasts.position(), broadcasts.size());
            EXPECT_FALSE(sent_plan.sampling_plan.request_ids.defined());
            EXPECT_TRUE(sent_plan.output_config.requests.empty());
        }
        completeFirstStage(executor, *wire);
    }
}

TEST_F(PPExecutorTpTest, MiddleTpLanesExecuteAndForwardCompleteInputsWithoutBroadcast) {
    ReplayTpBroadcast broadcasts;
    for (int rank : {0, 1}) {
        SCOPED_TRACE(rank);
        if (rank != 0) {
            broadcasts.replay();
        }
        auto       params = makeTpStageParams(1, rank);
        PPExecutor executor(params, nullptr, false);
        auto*      wire = attachTransport(executor);
        auto       plan = makePlan(params);
        /** Distinct lane values expose an accidental root rebroadcast at the receiver. */
        plan.model_input.combo_tokens             = plan.model_input.combo_tokens + rank * 10;
        plan.model_input.need_all_logits          = true;
        plan.model_input.need_all_hidden_states   = true;
        plan.model_input.kv_cache_group_tags      = {"swa", "full"};
        plan.model_input.kv_cache_block_id        = intTensor({11, 12, 21, 22}).reshape({2, 2, 1}) + rank * 100;
        plan.model_input.kv_cache_kernel_block_id = plan.model_input.kv_cache_block_id.clone();
        enqueuePlan(*wire, plan, rank != 0);
        auto* recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
        wire->on_send  = [&](const torch::Tensor&) {
            if (wire->sent_tensors.size() < 2) {
                EXPECT_EQ(broadcasts.position(), 0u);
            }
        };

        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        EXPECT_TRUE(torch::equal(recorded->inputs[0].combo_tokens.cpu(), plan.model_input.combo_tokens));
        EXPECT_TRUE(recorded->inputs[0].need_all_logits);
        EXPECT_TRUE(recorded->inputs[0].need_all_hidden_states);
        EXPECT_EQ(recorded->inputs[0].kv_cache_group_tags, plan.model_input.kv_cache_group_tags);
        EXPECT_TRUE(torch::equal(recorded->inputs[0].kv_cache_block_id.cpu(), plan.model_input.kv_cache_block_id));
        const auto forwarded = pp_serialization::deserializePlan(wire->sent_tensors[1]);
        EXPECT_TRUE(torch::equal(forwarded.model_input.combo_tokens, plan.model_input.combo_tokens));
        EXPECT_TRUE(torch::equal(forwarded.model_input.kv_cache_block_id, plan.model_input.kv_cache_block_id));
        EXPECT_EQ(forwarded.model_input.kv_cache_group_tags, plan.model_input.kv_cache_group_tags);
        EXPECT_TRUE(forwarded.model_input.need_all_logits);
        EXPECT_TRUE(forwarded.model_input.need_all_hidden_states);
        EXPECT_EQ(broadcasts.size(), 0u);
        if (rank != 0) {
            EXPECT_FALSE(forwarded.sampling_plan.request_ids.defined());
            EXPECT_EQ(broadcasts.position(), broadcasts.size());
        }
    }
}

/** PP receives updates for every group. Only groups with local layers need a block copy on this stage. */
TEST_F(PPExecutorTest, MiddleStageDecodesCacheUpdateMappingByGroup) {
    auto       params       = makeStageParams(/*pp_rank=*/1);
    auto       cache_config = test::makeSimpleMhaCacheConfig(1, 16, 4, DataType::TYPE_FP16);
    const auto peer         = test::makeSimpleLinearCacheConfig(1, 16, 4, DataType::TYPE_FP16);
    cache_config.setTopology({cache_config.group("default"), peer.group("linear")}, cache_config.topology().layers());
    ResourceContext resources;
    resources.cache_manager = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(resources.cache_manager->init());
    PPExecutor executor(params, resources.cache_manager, false);
    auto*      wire = attachTransport(executor);

    auto plan = makePlan(params);
    plan.model_input.kv_cache_group_tags      = {"default", "linear"};
    plan.model_input.kv_cache_block_id        = intTensor({1, 2, 3, 4}).reshape({2, 2, 1});
    plan.model_input.kv_cache_kernel_block_id = plan.model_input.kv_cache_block_id.clone();
    plan.model_input.kv_cache_update_mapping = intTensor({0, 3, 4, 1, 5, 6}).reshape({2, 3});

    enqueuePlan(*wire, plan);
    executor.setModel(std::make_unique<RecordingStageModel>(params.parallelism_config));

    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
}

/** Queued tasks retain metric ownership until their results are processed. */
TEST_F(PPExecutorTest, FirstPendingBatchKeepsTpsActiveAcrossEmptyRoundsAndExplicitDrain) {
    ScopedServingMetrics serving_metrics;
    for (int pp_size : {2, 3, 4}) {
        SCOPED_TRACE(pp_size);
        auto params                          = makeStageParams(0);
        params.model_config_.num_layers      = pp_size;
        params.parallelism_config.pp_size    = pp_size;
        params.parallelism_config.world_size = pp_size;
        params.parallelism_config.pp_stage_layer_counts.assign(pp_size, 1);
        PPExecutor executor(params, nullptr, false);
        enableMetrics(executor);
        auto* wire = attachTransport(executor);
        installModel<RecordingDraftModel>(executor);

        auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
        stream->setPPInflight();
        ScheduleOutput schedule;
        schedule.streams = {stream};
        ASSERT_TRUE(executor.process(schedule).ok());

        /** The reporters have no completed sample yet. Zero active count here would emit an idle zero. */
        auto expect_pending_active = [&]() {
            EXPECT_TRUE(stream->isPPInflight());
            EXPECT_FALSE(executor.tps_reporter_.collector_.hasMetrics());
            EXPECT_FALSE(executor.wall_tps_reporter_.collector_.hasMetrics());
            EXPECT_GT(executor.tps_reporter_.active_count_, 0);
            EXPECT_GT(executor.wall_tps_reporter_.active_count_, 0);
        };
        expect_pending_active();
        for (int round = 1; round < pp_size; ++round) {
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            expect_pending_active();
        }

        wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 20)));
        executor.drainPendingResults();
        EXPECT_FALSE(stream->isPPInflight());
        EXPECT_EQ(stream->completeTokenIdsVec(0).back(), 20);
        EXPECT_EQ(executor.tps_reporter_.active_count_, 0);
        EXPECT_EQ(executor.wall_tps_reporter_.active_count_, 0);
        EXPECT_TRUE(executor.tps_reporter_.collector_.hasMetrics());
        EXPECT_TRUE(executor.wall_tps_reporter_.collector_.hasMetrics());

        /** Repeated drain and slot reuse must neither reactivate a completed batch nor underflow the count. */
        executor.drainPendingResults();
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        EXPECT_EQ(executor.tps_reporter_.active_count_, 0);
        EXPECT_EQ(executor.wall_tps_reporter_.active_count_, 0);
    }
}

TEST_F(PPExecutorTest, FirstFakeResultIsConsumedWithoutDispatchOrMetrics) {
    auto       params = makeMtpParams(3);
    PPExecutor executor(params, nullptr, false);
    enableMetrics(executor);
    ResourceContext resources;
    auto            stream =
        PPExecutor::createMinFakeDecodeStream(params.model_config_, params.runtime_config, resources, params.sp_config);
    const auto                     history = stream->completeTokenIdsVec(0);
    StreamGroups                   stream_groups;
    int64_t                        schedule_time_us = 0;
    RtpLLMExecutorMetricsCollector executor_collector;
    stream_groups    = StreamGroups({stream});
    schedule_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - 100000;

    /** An empty fake result must be consumed without dispatching or stealing the next result. */
    PPExecutionResult fake_result;
    PPExecutionResult next_result;
    next_result.request_ids       = torch::tensor({101}, torch::kInt64);
    next_result.new_token_ids     = intTensor({7}).reshape({1, 1});
    next_result.new_token_lengths = intTensor({1});
    auto  transport               = std::make_unique<InMemoryPPTransport>();
    auto* recorded_transport      = transport.get();
    for (const auto& result : {fake_result, next_result}) {
        transport->enqueueObject(pp_serialization::serializeExecutionResult(result));
    }
    executor.transport_ = std::move(transport);

    const auto snapshot = PPBatchStreamProcessor::captureExecution(stream_groups);
    /** Completion uses the submitted batch's fake flag, not the stream's current flag. */
    stream->setIsFakeStream(false);
    executor.receiveAndProcessResult(snapshot, schedule_time_us, executor_collector);
    stream->setIsFakeStream(true);
    EXPECT_EQ(recorded_transport->receive_index.load(), 2);
    EXPECT_EQ(stream->completeTokenIdsVec(0), history);
    EXPECT_FALSE(executor.tps_reporter_.collector_.hasMetrics());
    EXPECT_FALSE(executor.wall_tps_reporter_.collector_.hasMetrics());
    const auto received = pp_serialization::deserializeExecutionResult(executor.receiveObject(kPPResultGroupName));
    EXPECT_EQ(tensorToVector<int64_t>(received.request_ids), (std::vector<int64_t>{101}));
    EXPECT_EQ(tensorToVector<int32_t>(received.new_token_ids), (std::vector<int32_t>{7}));
    EXPECT_EQ(recorded_transport->receive_index.load(), 4);
}

TEST_F(PPExecutorTest, FirstPrefillCountsInputWorkEvenWhenSamplingFails) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        SCOPED_TRACE(type);
        auto params                              = makeMtpParams(3);
        params.sp_config.type                    = type;
        params.sp_config.sp_dspark_mask_token_id = 63;
        PPExecutor executor(params, nullptr, false);
        enableMetrics(executor);
        auto accepted = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2, 3, 4}, 0);
        auto failed   = makeStream(ResourceContext{}, params.model_config_, 202, {5, 6}, 0);
        accepted->setReuseLength(1);
        accepted->generate_input_->priority = 1;
        failed->generate_input_->priority   = 2;

        PPExecutionResult result;
        result.request_ids = torch::tensor({101, 202}, torch::kInt64);
        result.request_errors.resize(2);
        result.request_errors[1] = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "prefill sampling failed");

        StreamGroups::TokenCountsByPriority     counts;
        RtpLLMSpeculativeEngineMetricsCollector sp_collector;
        executor.collectTokenCounts(
            PPBatchStreamProcessor::captureExecution(StreamGroups({accepted, failed})), result, counts, sp_collector);
        ASSERT_EQ(counts.size(), 2u);
        EXPECT_EQ(counts.at(1).context, 3);
        EXPECT_EQ(counts.at(1).context_with_cache, 4);
        EXPECT_EQ(counts.at(1).generate, 0);
        EXPECT_EQ(counts.at(1).total, 3);
        EXPECT_EQ(counts.at(2).context, 2);
        EXPECT_EQ(counts.at(2).context_with_cache, 2);
        EXPECT_EQ(counts.at(2).generate, 0);
        EXPECT_EQ(counts.at(2).total, 2);
        EXPECT_EQ(sp_collector.total_stream_num, 0);
        EXPECT_EQ(sp_collector.total_propose_token_num, 0);
        EXPECT_EQ(sp_collector.total_accepted_token_num, 0);
    }
}

TEST_F(PPExecutorTest, FirstReturnedAcceptanceSurvivesBudgetClippingAndCancellation) {
    ScopedServingMetrics serving_metrics;
    auto                 params = makeMtpParams(3);
    auto                 cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(cache_manager->init());
    PPExecutor executor(params, cache_manager, false);
    enableMetrics(executor);
    ResourceContext resources;
    resources.cache_manager                      = cache_manager;
    auto                               accepted  = makeStream(resources, params.model_config_, 101, {1, 2}, 0);
    auto                               capped    = makeStream(resources, params.model_config_, 202, {3, 4}, 0);
    auto                               failed    = makeStream(resources, params.model_config_, 303, {5, 6}, 0);
    auto                               cancelled = makeStream(resources, params.model_config_, 404, {7, 8}, 0);
    const std::list<GenerateStreamPtr> streams{accepted, capped, failed, cancelled};
    for (const auto& stream : streams) {
        stream->generateConfig()->max_new_tokens = 8;
        stream->generate_input_->priority        = 1;
        auto buffer                              = std::make_shared<SpeculativeExecutorStreamOutput>();
        buffer->propose_step                     = 3;
        buffer->tokens                           = torch::zeros({1, 4}, torch::kInt32);
        stream->setSPOutputBuffer(buffer);
        stream->fakeInitKVBlock(4);
        stream->setIsContextStream(false);
        stream->setPPInflight();
    }
    capped->generateConfig()->max_new_tokens = 1;
    capped->generate_input_->priority        = 2;
    cancelled->generate_input_->priority     = 2;
    cancelled->reportError(ErrorCode::CANCELLED, "cancelled while in flight");

    StreamGroups                   stream_groups;
    int64_t                        schedule_time_us = 0;
    RtpLLMExecutorMetricsCollector executor_collector;
    stream_groups    = StreamGroups(streams);
    schedule_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - 100000;
    PPExecutionResult result;
    result.request_ids   = torch::tensor({101, 202, 303, 404}, torch::kInt64);
    result.new_token_ids = intTensor({10, 11, 12, 13}).repeat({4, 1});
    /** The second row returns all accepted tokens; only the first-stage write is capped. */
    result.new_token_lengths = intTensor({2, 4, 1, 3});
    result.new_token_ids[2].zero_();
    result.propose_token_ids = intTensor({20, 21, 22}).repeat({4, 1});
    result.request_outputs.resize(4);
    result.request_errors.resize(4);
    result.request_errors[2] = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "failed placeholder");
    auto transport           = std::make_unique<InMemoryPPTransport>();
    transport->enqueueObject(pp_serialization::serializeExecutionResult(result));
    executor.transport_ = std::move(transport);

    StreamGroups::TokenCountsByPriority     counts;
    RtpLLMSpeculativeEngineMetricsCollector sp_collector;
    const auto                              snapshot = PPBatchStreamProcessor::captureExecution(stream_groups);
    executor.collectTokenCounts(snapshot, result, counts, sp_collector);
    executor.receiveAndProcessResult(snapshot, schedule_time_us, executor_collector);
    EXPECT_EQ(accepted->seqLength(), 4);
    EXPECT_EQ(capped->seqLength(), 3);
    EXPECT_TRUE(capped->hasEvent(StreamEvents::GenerateDone));
    EXPECT_EQ(failed->seqLength(), 2);
    EXPECT_EQ(cancelled->seqLength(), 2);
    ASSERT_EQ(counts.size(), 2u);
    EXPECT_EQ(counts.at(1).generate, 2);
    EXPECT_EQ(counts.at(1).total, 2);
    /** A successful returned row is counted even if its request was cancelled on the first stage. */
    EXPECT_EQ(counts.at(2).generate, 7);
    EXPECT_EQ(counts.at(2).total, 7);
    EXPECT_EQ(counts.at(1).context + counts.at(2).context, 0);
    EXPECT_EQ(sp_collector.spec_steps, 3);
    EXPECT_EQ(sp_collector.total_stream_num, 3);
    EXPECT_EQ(sp_collector.total_propose_token_num, 9);
    EXPECT_EQ(sp_collector.total_accepted_token_num, 9);
    for (const auto* collector : {&executor.tps_reporter_.collector_, &executor.wall_tps_reporter_.collector_}) {
        EXPECT_EQ(collector->generateTPS(), 9);
        EXPECT_EQ(collector->totalTPS(), 9);
        const auto priorities = collector->priorityCollectorsForReport();
        ASSERT_EQ(priorities.size(), 2u);
        EXPECT_EQ(priorities.at(1).generateTPS(), 2);
        EXPECT_EQ(priorities.at(2).generateTPS(), 7);
    }
    for (const auto& stream : streams) {
        EXPECT_FALSE(stream->isPPInflight());
    }
}

TEST_F(PPExecutorTest, GrammarMetricsAreReportedOnlyByFirstStageTpRoots) {
    ScopedServingMetrics     serving_metrics;
    std::vector<std::string> vocab;
    for (int i = 0; i < 128; ++i) {
        vocab.emplace_back(1, static_cast<char>(i));
    }
    const auto tokenizer_json =
        xgrammar::TokenizerInfo(vocab, xgrammar::VocabType::RAW, 128, std::vector<int32_t>{0}).SerializeJSON();
    struct TestCase {
        int  world_rank;
        bool warmup;
        bool reports;
    };
    // PP=3, TP=2, DP=2: both first-stage DP roots, a TP peer, middle/tail roots and warmup.
    for (const auto& test_case : {TestCase{0, false, true},
                                  TestCase{2, false, true},
                                  TestCase{1, false, false},
                                  TestCase{4, false, false},
                                  TestCase{8, false, false},
                                  TestCase{0, true, false}}) {
        SCOPED_TRACE(testing::Message() << "world_rank=" << test_case.world_rank << ", warmup=" << test_case.warmup);
        auto params                               = makeStageParams(test_case.world_rank / 4);
        params.parallelism_config.tp_size         = 2;
        params.parallelism_config.dp_size         = 2;
        params.parallelism_config.world_size      = 12;
        params.parallelism_config.world_rank      = test_case.world_rank;
        params.parallelism_config.dp_rank         = (test_case.world_rank % 4) / 2;
        params.parallelism_config.tp_rank         = test_case.world_rank % 2;
        params.grammar_config.tokenizer_info_json = tokenizer_json;
        params.grammar_config.num_workers         = 1;
        params.grammar_config.compile_timeout_ms  = 30000;
        auto monitor                              = std::make_shared<kmonitor::KMonitor>("pp_grammar_metrics_test");
        monitor->SetServiceName("");
        const kmonitor::MetricsTags tags("dp_rank", std::to_string(params.parallelism_config.dp_rank));
        params.metrics_reporter = std::make_shared<kmonitor::MetricsReporter>(monitor, "", tags);
        PPExecutor executor(params, nullptr, test_case.warmup);
        auto       backend = LogitsProcessorFactory::grammarBackend();
        ASSERT_NE(backend, nullptr);

        std::set<std::string> suffixes = {"overload_qps",
                                          "compile_inflight",
                                          "verdict_cache_bytes",
                                          "total_cache_budget_bytes",
                                          "compiler_cache_budget_bytes",
                                          "verdict_cache_budget_bytes"};
        if (test_case.world_rank == 0 && !test_case.warmup) {
            // Exercise the full event chain once; other configurations only check reporter routing.
            for (int attempt = 0; attempt < 2; ++attempt) {
                ASSERT_TRUE(backend->createMatcherFromKey({"regex", "[ab]+"}).ok());
                ASSERT_FALSE(backend->createMatcherFromKey({"json", "{"}).ok());
            }
            EXPECT_EQ(backend->stats().compile_total, 2);
            EXPECT_EQ(backend->stats().cache_hit, 1);
            EXPECT_EQ(backend->stats().invalid_hit, 1);
            suffixes.insert({"compile_qps", "compile_invalid_qps", "cache_hit_qps", "compile_latency_us"});
        }
        backend->reportOverload();

        std::set<std::string> expected;
        if (test_case.reports) {
            for (const auto& suffix : suffixes) {
                expected.insert("rtp_llm_grammar_" + suffix);
            }
        }
        kmonitor::MetricsCollector snapshot;
        monitor->GetMetrics(&snapshot, {kmonitor::NORMAL}, 10000);
        std::set<std::string> seen;
        for (const auto* record : snapshot.GetRecords().getRecords()) {
            for (const auto* value : record->Values()) {
                if (value->Name().find("grammar_") == std::string::npos) {
                    continue;
                }
                EXPECT_TRUE(seen.insert(value->Name()).second);
                EXPECT_EQ(record->Tags()->FindTag("pp_rank"), "");
                EXPECT_EQ(record->Tags()->FindTag("dp_rank"), tags.FindTag("dp_rank"));
            }
        }
        EXPECT_EQ(seen, expected);
    }
}

TEST_F(PPExecutorTest, FirstResultMetricsAreRestrictedToItsTpRootInEachDpReplica) {
    ScopedServingMetrics serving_metrics;
    for (int world_rank = 0; world_rank < 12; ++world_rank) {
        SCOPED_TRACE(world_rank);
        auto params                                     = makeMtpParams(3);
        params.model_config_.num_layers                 = 3;
        params.parallelism_config.pp_stage_layer_counts = {1, 1, 1};
        params.parallelism_config.pp_size               = 3;
        params.parallelism_config.tp_size               = 2;
        params.parallelism_config.dp_size               = 2;
        params.parallelism_config.world_size            = 12;
        params.parallelism_config.world_rank            = world_rank;
        params.parallelism_config.pp_rank               = world_rank / 4;
        params.parallelism_config.dp_rank               = (world_rank % 4) / 2;
        params.parallelism_config.tp_rank               = world_rank % 2;
        PPExecutor executor(params, nullptr, false);
        enableMetrics(executor);

        auto first  = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 0);
        auto second = makeStream(ResourceContext{}, params.model_config_, 202, {3, 4, 5}, 0);
        for (const auto& stream : {first, second}) {
            stream->setIsContextStream(false);
            stream->generate_input_->priority = 7;
        }
        StreamGroups                   stream_groups;
        int64_t                        schedule_time_us = 0;
        RtpLLMExecutorMetricsCollector executor_collector;
        stream_groups    = StreamGroups({first, second});
        const auto now   = autil::TimeUtility::currentTimeInMicroSeconds();
        schedule_time_us = now - 100000;

        /** Verify uses prefill-shaped model inputs, but represents two decode requests. */
        GptModelInputs model_input;
        model_input.is_target_verify = true;
        model_input.input_lengths    = intTensor({4, 4});
        model_input.sequence_lengths = intTensor({});
        model_input.combo_tokens     = intTensor({2, 10, 11, 12, 5, 20, 21, 22});
        executor.collectExecutorMetrics(model_input, true, stream_groups.maxSeqLen(), executor_collector);
        PPExecutionResult result;
        result.request_ids = torch::tensor({101, 202}, torch::kInt64);
        result.request_errors.resize(2);
        result.new_token_lengths = intTensor({2, 4});
        StreamGroups::TokenCountsByPriority     counts;
        RtpLLMSpeculativeEngineMetricsCollector sp_collector;
        executor.collectTokenCounts(
            PPBatchStreamProcessor::captureExecution(stream_groups), result, counts, sp_collector);

        const auto before = autil::TimeUtility::currentTimeInMicroSeconds();
        executor.reportResultMetrics(schedule_time_us, executor_collector, counts, sp_collector);
        const auto after   = autil::TimeUtility::currentTimeInMicroSeconds();
        const bool reports = params.parallelism_config.pp_rank == 0 && params.parallelism_config.tp_rank == 0;
        if (reports) {
            EXPECT_EQ(executor_collector.generate_batch_size, 2);
            EXPECT_EQ(executor_collector.context_batch_size, 0);
            EXPECT_EQ(executor_collector.execute_token_size, 8);
            EXPECT_EQ(executor_collector.max_seq_len, 3);
            EXPECT_GE(sp_collector.step_latency_us, before - schedule_time_us);
            EXPECT_LE(sp_collector.step_latency_us, after - schedule_time_us);
            EXPECT_EQ(sp_collector.spec_steps, 3);
            EXPECT_EQ(sp_collector.total_stream_num, 2);
            EXPECT_EQ(sp_collector.total_propose_token_num, 6);
            EXPECT_EQ(sp_collector.total_accepted_token_num, 6);
        } else {
            EXPECT_EQ(executor_collector.generate_batch_size, 0);
            EXPECT_EQ(executor_collector.execute_token_size, 0);
            EXPECT_EQ(sp_collector.step_latency_us, 0);
        }
        for (const auto* collector : {&executor.tps_reporter_.collector_, &executor.wall_tps_reporter_.collector_}) {
            EXPECT_EQ(collector->hasMetrics(), reports);
            EXPECT_EQ(collector->generateTPS(), reports ? 6 : 0);
            const auto priorities = collector->priorityCollectorsForReport();
            if (reports) {
                ASSERT_EQ(priorities.size(), 1u);
                EXPECT_EQ(priorities.at(7).generateTPS(), 6);
            } else {
                EXPECT_TRUE(priorities.empty());
            }
        }
        EXPECT_EQ(sp_collector.propose_step_latency_us, 0);
        EXPECT_EQ(sp_collector.score_step_latency_us, 0);
        EXPECT_EQ(sp_collector.speculative_sampler_latency_us, 0);
    }
}

TEST_F(PPExecutorTest, FirstWarmupAndDisabledReporterDoNotReportResults) {
    for (bool warm_up : {false, true}) {
        SCOPED_TRACE(warm_up);
        auto       params = makeMtpParams(3);
        PPExecutor executor(params, nullptr, warm_up);
        if (warm_up) {
            enableMetrics(executor);
        }
        auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 0);
        stream->setIsContextStream(false);
        StreamGroups                   stream_groups;
        int64_t                        schedule_time_us = 0;
        RtpLLMExecutorMetricsCollector executor_collector;
        stream_groups    = StreamGroups({stream});
        schedule_time_us = autil::TimeUtility::currentTimeInMicroSeconds() - 100000;
        PPExecutionResult result;
        result.request_ids = torch::tensor({101}, torch::kInt64);
        result.request_errors.resize(1);
        result.new_token_lengths = intTensor({4});
        StreamGroups::TokenCountsByPriority     counts;
        RtpLLMSpeculativeEngineMetricsCollector sp_collector;
        executor.collectTokenCounts(
            PPBatchStreamProcessor::captureExecution(stream_groups), result, counts, sp_collector);
        executor.reportResultMetrics(schedule_time_us, executor_collector, counts, sp_collector);

        EXPECT_EQ(sp_collector.step_latency_us, 0);
        EXPECT_FALSE(executor.tps_reporter_.collector_.hasMetrics());
        EXPECT_FALSE(executor.wall_tps_reporter_.collector_.hasMetrics());
        if (!warm_up) {
            EXPECT_TRUE(counts.empty());
            EXPECT_EQ(sp_collector.total_stream_num, 0);
        }
    }
}

TEST_F(PPExecutorTest, FirstQueuedTasksKeepTheirMetricsUntilResultProcessing) {
    ScopedServingMetrics serving_metrics;
    auto                 params = makeMtpParams(3);
    auto cache = std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(cache->init());
    PPExecutor executor(params, cache, false);
    auto       monitor = std::make_shared<kmonitor::KMonitor>("pp_sampling_metrics_test");
    monitor->SetServiceName("");
    kmonitor::MetricsTags base_tags("dp_rank", "0");
    executor.metrics_reporter_      = std::make_shared<kmonitor::MetricsReporter>(monitor, "", base_tags);
    int64_t snapshot_time_ms        = 0;
    auto    expect_executor_metrics = [&](int64_t model_forward_us, int64_t sample_input_us) {
        const std::unordered_map<std::string, int64_t> durations{{"rtp_llm_model_forward_us", model_forward_us},
                                                                    {"rtp_llm_sample_input_us", sample_input_us}};
        kmonitor::MetricsCollector                     snapshot;
        monitor->GetMetrics(&snapshot, {kmonitor::NORMAL}, snapshot_time_ms += 10000);
        std::unordered_map<std::string, size_t> samples;
        for (const auto* record : snapshot.GetRecords().getRecords()) {
            for (const auto* value : record->Values()) {
                const auto duration = durations.find(value->Name());
                if (duration == durations.end()) {
                    continue;
                }
                ++samples[duration->first];
                EXPECT_EQ(record->Tags()->FindTag("dp_rank"), "0");
                EXPECT_EQ(record->Tags()->FindTag("pp_rank"), "0");
                kmonitor::MinMaxCalculator expected;
                expected.Add(duration->second);
                EXPECT_EQ(value->Value(), expected.ToString());
            }
        }
        for (const auto& [name, duration] : durations) {
            EXPECT_EQ(samples[name], duration > 0 ? 1u : 0u) << name;
        }
    };
    auto*           wire = attachTransport(executor);
    ResourceContext resources;
    resources.cache_manager = cache;
    auto decode             = makeStream(resources, params.model_config_, 101, {1, 2}, 0);
    auto prefill            = makeStream(resources, params.model_config_, 202, {3, 4, 5}, 0);
    for (const auto& stream : {decode, prefill}) {
        stream->generateConfig()->max_new_tokens = 8;
        stream->fakeInitKVBlock(4);
        stream->setPPInflight();
        auto sp_buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buffer->propose_step = 3;
        sp_buffer->tokens       = torch::zeros({1, 4}, torch::kInt32);
        stream->setSPOutputBuffer(sp_buffer);
    }
    decode->setIsContextStream(false);

    PPExecutionResult decode_result;
    decode_result.request_ids       = torch::tensor({101}, torch::kInt64);
    decode_result.new_token_ids     = intTensor({10, 11, 12, 13}).reshape({1, 4});
    decode_result.new_token_lengths = intTensor({4});
    decode_result.propose_token_ids = intTensor({20, 21, 22}).reshape({1, 3});
    decode_result.request_errors.resize(1);
    decode_result.request_outputs.resize(1);
    auto prefill_result              = decode_result;
    prefill_result.request_ids       = torch::tensor({202}, torch::kInt64);
    prefill_result.new_token_ids     = intTensor({14}).reshape({1, 1});
    prefill_result.new_token_lengths = intTensor({1});
    prefill_result.sample_input_us   = 456;

    int receive_count = 0;
    wire->on_receive  = [&](const torch::Tensor&) {
        /** The next length receive separates batch reports, so aggregation cannot hide mixed task metrics. */
        if (++receive_count == 3) {
            EXPECT_EQ(decode->seqLength(), 6);
            expect_executor_metrics(123, 0);
            EXPECT_EQ(executor.tps_reporter_.collector_.generateTPS(), 4);
            EXPECT_FALSE(executor.tps_reporter_.collector_.hasContextTPS());
        }
    };

    const auto                     schedule_time = autil::TimeUtility::currentTimeInMicroSeconds();
    RtpLLMExecutorMetricsCollector decode_collector;
    decode_collector.pp_rank             = 0;
    decode_collector.generate_batch_size = 1;
    decode_collector.execute_token_size  = 4;
    decode_collector.model_forward_us    = 123;
    RtpLLMExecutorMetricsCollector prefill_collector;
    prefill_collector.pp_rank            = 0;
    prefill_collector.context_batch_size = 1;
    prefill_collector.execute_token_size = 3;
    prefill_collector.model_forward_us   = 789;

    /** Distinct collectors queued together expose accidental sharing of per-batch metrics. */
    executor.enqueueResultRecvTask({PPBatchStreamProcessor::captureExecution(StreamGroups({decode})),
                                schedule_time - 100000,
                                decode_collector,
                                {},
                                {}});
    executor.enqueueResultRecvTask({PPBatchStreamProcessor::captureExecution(StreamGroups({prefill})),
                                schedule_time,
                                prefill_collector,
                                {},
                                {}});
    decode_collector.model_forward_us  = 999;
    prefill_collector.model_forward_us = 999;
    EXPECT_EQ(decode->seqLength(), 2);
    EXPECT_EQ(prefill->seqLength(), 3);

    for (const auto& result : {decode_result, prefill_result}) {
        wire->enqueueObject(pp_serialization::serializeExecutionResult(result));
    }
    executor.drainPendingResults();
    EXPECT_EQ(receive_count, 4);
    EXPECT_EQ(decode->seqLength(), 6);
    EXPECT_EQ(prefill->seqLength(), 4);
    expect_executor_metrics(789, 456);
    EXPECT_EQ(executor.tps_reporter_.collector_.generateTPS(), 4);
    EXPECT_EQ(executor.tps_reporter_.collector_.totalTPS(), 7);
    EXPECT_TRUE(executor.tps_reporter_.collector_.hasContextTPS());
    EXPECT_EQ(executor.wall_tps_reporter_.collector_.generateTPS(), 4);
    EXPECT_EQ(executor.wall_tps_reporter_.collector_.totalTPS(), 7);
}

TEST_F(PPExecutorTest, FirstDecodeMetricsCountSequencesAndFilterErrorsByRequest) {
    auto params           = makeMtpParams(3);
    params.sp_config.type = SP_TYPE_NONE;
    PPExecutor executor(params, nullptr, false);
    enableMetrics(executor);
    auto accepted                       = makeStream(ResourceContext{}, params.model_config_, 202, {5, 6}, 2);
    auto failed                         = makeStream(ResourceContext{}, params.model_config_, 303, {7, 8}, 3);
    accepted->generate_input_->priority = 1;
    failed->generate_input_->priority   = 2;
    accepted->setIsContextStream(false);
    failed->setIsContextStream(false);

    /** A decode batch has one error entry per request, even when each request has several sequences. */
    const StreamGroups groups({failed, accepted});
    PPExecutionResult  result;
    result.request_ids = torch::tensor({303, 202}, torch::kInt64);
    result.request_errors.resize(2);
    result.request_errors[0] = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "decode sampling failed");

    StreamGroups::TokenCountsByPriority     counts;
    RtpLLMSpeculativeEngineMetricsCollector sp_collector;
    executor.collectTokenCounts(PPBatchStreamProcessor::captureExecution(groups), result, counts, sp_collector);
    ASSERT_EQ(counts.size(), 1u);
    EXPECT_EQ(counts.at(1).context, 0);
    EXPECT_EQ(counts.at(1).context_with_cache, 0);
    EXPECT_EQ(counts.at(1).generate, 2);
    EXPECT_EQ(counts.at(1).total, 2);
    EXPECT_EQ(counts.count(2), 0u);
    EXPECT_EQ(sp_collector.total_stream_num, 0);
    EXPECT_EQ(sp_collector.total_propose_token_num, 0);
    EXPECT_EQ(sp_collector.total_accepted_token_num, 0);
}

/** Middle: consume upstream activations, execute locally and publish model outputs. */
TEST_F(PPExecutorTest, MiddleForwardsOriginalPayloadWhileCopyingMultimodalInputsToCuda) {
    auto       params = makeStageParams(1);
    PPExecutor executor(params, nullptr, false);
    auto*      wire                       = attachTransport(executor);
    auto       plan                       = makePlan(params);
    const auto options                    = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
    plan.model_input.multimodal_features  = std::vector<torch::Tensor>{torch::arange(8, options).reshape({2, 4})};
    plan.model_input.mm_extra_input       = std::vector<torch::Tensor>{torch::arange(6, options)};
    plan.model_input.engram_token_windows = torch::arange(20, torch::kInt32).reshape({5, 4});
    plan.model_input.mm_features_spans    = torch::tensor({0, 0, 2}, torch::kInt64).reshape({1, 3});
    enqueuePlan(*wire, plan);
    const auto cpu_plan = pp_serialization::deserializePlan(wire->received_tensors[1]);
    ASSERT_TRUE(cpu_plan.model_input.multimodal_features.has_value());
    ASSERT_TRUE(cpu_plan.model_input.mm_extra_input.has_value());
    EXPECT_TRUE(cpu_plan.model_input.multimodal_features->at(0).is_cpu());
    EXPECT_TRUE(cpu_plan.model_input.mm_extra_input->at(0).is_cpu());
    EXPECT_TRUE(torch::equal(cpu_plan.model_input.engram_token_windows, plan.model_input.engram_token_windows));
    EXPECT_TRUE(torch::equal(cpu_plan.model_input.mm_features_spans, plan.model_input.mm_features_spans));

    const void* received_payload   = nullptr;
    int         forwarded_payloads = 0;
    wire->on_receive               = [&](const torch::Tensor& tensor) {
        if (wire->receive_index.load() == 1) {
            received_payload = tensor.data_ptr();
        }
    };
    wire->on_send = [&](const torch::Tensor& tensor) {
        if (wire->sent_tensors.size() == 1) {
            EXPECT_TRUE(tensor.is_cpu());
            EXPECT_NE(received_payload, nullptr);
            EXPECT_EQ(tensor.data_ptr(), received_payload);
            ++forwarded_payloads;
        }
    };
    auto* recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);

    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_EQ(forwarded_payloads, 1);
    EXPECT_TRUE(torch::equal(wire->sent_tensors[1], wire->received_tensors[1]));
    ASSERT_EQ(recorded->inputs.size(), 1u);
    const auto& input = recorded->inputs[0];
    ASSERT_TRUE(input.multimodal_features.has_value());
    ASSERT_TRUE(input.mm_extra_input.has_value());
    EXPECT_TRUE(input.multimodal_features->at(0).is_cuda());
    EXPECT_TRUE(input.mm_extra_input->at(0).is_cuda());
    EXPECT_TRUE(torch::equal(input.multimodal_features->at(0).cpu(), cpu_plan.model_input.multimodal_features->at(0)));
    EXPECT_TRUE(torch::equal(input.mm_extra_input->at(0).cpu(), cpu_plan.model_input.mm_extra_input->at(0)));
    EXPECT_TRUE(torch::equal(input.engram_token_windows.cpu(), plan.model_input.engram_token_windows));
    EXPECT_TRUE(torch::equal(input.mm_features_spans.cpu(), plan.model_input.mm_features_spans));
}

TEST_F(PPExecutorTest, MiddlePassesActivationsThroughTargetForEachExecutionPhase) {
    for (int phase : {0, 1, 2}) {
        SCOPED_TRACE(phase);
        auto       params = makeStageParams(1, phase == 2 ? SP_TYPE_MTP : SP_TYPE_NONE);
        PPExecutor executor(params, nullptr, false);
        auto*      wire = attachTransport(executor);
        const auto plan = makePlan(params, phase != 0);
        enqueuePlan(*wire, plan);
        auto* recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        ASSERT_EQ(recorded->inputs.size(), 1u);
        EXPECT_EQ(recorded->has_input, std::vector<bool>{true});
        EXPECT_EQ(recorded->has_output, std::vector<bool>{true});
        EXPECT_EQ(recorded->inputs[0].is_target_verify, phase == 2);
        EXPECT_TRUE(torch::equal(recorded->received_hidden[0],
                                 activations(plan.model_input.combo_tokens.numel()).tensors.at("hidden_states")));
        ASSERT_EQ(wire->sent_tensors.size(), 5u);
        EXPECT_TRUE(torch::equal(wire->sent_tensors.back(), recorded->hidden_buffer.narrow(1, 0, 2)));
        EXPECT_TRUE(executor.sampling_states_.empty());
        EXPECT_EQ(executor.draft_model_, nullptr);
        EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
    }
}

TEST_F(PPExecutorTest, MiddleEmptyPlanSkipsTargetExecutionWithoutStopping) {
    auto       params = makeStageParams(1);
    PPExecutor executor(params, nullptr, false);
    auto*      wire               = attachTransport(executor);
    auto*      recorded           = installModel<RecordingStageModel>(executor, params.parallelism_config);
    int        profile_calls      = 0;
    executor.profile_step_start_  = [&] { ++profile_calls; };
    executor.profile_step_finish_ = [&] { ++profile_calls; };
    PPExecutionPlan plan;
    plan.model_input.skip_run = true;
    enqueuePlan(*wire, plan);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_EQ(wire->sent_tensors.size(), 2u);
    EXPECT_FALSE(executor.stopped_);
    EXPECT_TRUE(recorded->inputs.empty());
    EXPECT_EQ(profile_calls, 0);
    EXPECT_EQ(wire->receive_index.load(), 2u);
    enqueuePlan(*wire, makePlan(params));
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_EQ(recorded->inputs.size(), 1u);
    EXPECT_EQ(profile_calls, 2);
    EXPECT_FALSE(executor.stopped_);
    EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
}

/** Last-stage sampling retains request state and returns results for every completed batch. */
TEST_F(PPExecutorTest, LastSamplesAcrossRoundsWithoutReinitializingRequestState) {
    auto       params = makeStageParams(2);
    PPExecutor executor(params, nullptr, false);
    auto*      wire       = attachTransport(executor);
    auto       target     = std::make_unique<RecordingStageModel>(params.parallelism_config);
    auto*      recorded   = target.get();
    recorded->next_tokens = {7, 8};
    executor.setModel(std::move(target));
    std::unordered_map<RequestId, int32_t> history_lengths;
    auto                                   prefill = makePlan(params, false, false, history_lengths);
    prefill.sampling_plan.random_seeds             = {123, 456};
    prefill.sampling_plan.do_sample.fill_(true);
    prefill.sampling_plan.top_k.fill_(2);
    prefill.output_config.return_all_hidden_states = true;
    for (auto& request : prefill.output_config.requests) {
        request.return_all_hidden_states = true;
    }
    prefill.model_input.need_all_hidden_states = true;
    enqueuePlan(*wire, prefill);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    ASSERT_EQ(wire->sent_tensors.size(), 2u);
    auto first = lastResult(*wire);
    EXPECT_GT(first.sample_input_us, 0);
    EXPECT_EQ(tensorToVector<int32_t>(first.new_token_ids), (std::vector<int32_t>{7, 8}));
    EXPECT_TRUE(torch::equal(first.request_outputs[0].all_hidden_states,
                             recorded->hidden_buffer.narrow(0, 0, 2).narrow(1, 0, 2).cpu()));
    EXPECT_TRUE(torch::equal(first.request_outputs[1].all_hidden_states,
                             recorded->hidden_buffer.narrow(0, 2, 3).narrow(1, 0, 2).cpu()));
    EXPECT_TRUE(recorded->hidden_requests.empty());
    EXPECT_EQ(tensorToVector<int32_t>(first.new_token_lengths), (std::vector<int32_t>{1, 1}));
    EXPECT_FALSE(first.propose_token_ids.defined());
    const auto generator                                         = executor.sampling_states_.at(101).sampling.generator;
    const auto rng_before                                        = generator.get_state();
    auto       processor                                         = std::make_shared<RecordingLogitsProcessor>();
    executor.sampling_states_.at(101).sampling.logits_processors = {processor};

    auto decode = makePlan(params, true, false, history_lengths);
    EXPECT_EQ(tensorToVector<int32_t>(decode.sampling_plan.token_ids), (std::vector<int32_t>{7, 8}));
    EXPECT_EQ(tensorToVector<int64_t>(decode.sampling_plan.token_offsets), (std::vector<int64_t>{0, 1, 2}));
    EXPECT_EQ(history_lengths.at(101), 3);
    EXPECT_EQ(history_lengths.at(202), 4);
    decode.sampling_plan.random_seeds = {999, 999};
    decode.sampling_plan.do_sample.fill_(true);
    decode.sampling_plan.top_k.fill_(2);
    recorded->next_tokens = {11, 21};
    enqueuePlan(*wire, decode);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    ASSERT_EQ(wire->sent_tensors.size(), 4u);
    const auto result = lastResult(*wire);
    EXPECT_GT(result.sample_input_us, 0);
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids), (std::vector<int32_t>{11, 21}));
    EXPECT_EQ(executor.sampling_states_.at(101).sampling.generator, generator);
    EXPECT_EQ(executor.sampling_states_.at(101).token_history, (std::vector<std::vector<int32_t>>{{1, 2, 7}}));
    EXPECT_EQ(executor.sampling_states_.at(202).token_history, (std::vector<std::vector<int32_t>>{{3, 4, 5, 8}}));
    EXPECT_EQ(generator.current_seed(), 123);
    EXPECT_FALSE(torch::equal(generator.get_state(), rng_before));
    ASSERT_EQ(processor->committed_tokens.size(), 1u);
    EXPECT_EQ(tensorToVector<int32_t>(processor->committed_tokens[0]), std::vector<int32_t>{11});
    EXPECT_EQ(recorded->has_input, (std::vector<bool>{true, true}));
    EXPECT_EQ(recorded->has_output, (std::vector<bool>{false, false}));
}

TEST_F(PPExecutorTest, LastHistoryDeltasMatchFullHistorySamplingAcrossReorderedAndPausedRequests) {
    auto                     params = makeStageParams(2);
    std::vector<std::string> vocabulary(64);
    for (size_t token = 0; token < vocabulary.size(); ++token) {
        vocabulary[token] = "unused" + std::to_string(token);
    }
    vocabulary[0]                             = "a";
    vocabulary[1]                             = "b";
    vocabulary[2]                             = "c";
    vocabulary[3]                             = "d";
    vocabulary[63]                            = "<eos>";
    params.grammar_config.num_workers         = 1;
    params.grammar_config.tokenizer_info_json = xgrammar_impl::serializeTokenizerInfo(
        vocabulary, R"({"vocab_size":64,"stop_token_ids":[63],"vocab_type":"RAW","add_prefix_space":false})");
    PPExecutor delta(params, nullptr, false);
    PPExecutor full(params, nullptr, false);
    ASSERT_NE(LogitsProcessorFactory::grammarBackend(), nullptr);

    GenerateConfig multi_config;
    multi_config.max_new_tokens                 = 16;
    multi_config.num_return_sequences           = 2;
    multi_config.do_sample                      = true;
    multi_config.top_k                          = 4;
    multi_config.temperature                    = .8f;
    multi_config.random_seed                    = 123;
    multi_config.repetition_penalty             = 1.7f;
    multi_config.presence_penalty               = .4f;
    multi_config.frequency_penalty              = .6f;
    multi_config.no_repeat_ngram_size           = 2;
    multi_config.return_all_probs               = ReturnAllProbsMode::DEFAULT;
    auto grammar_config_request                 = multi_config;
    grammar_config_request.num_return_sequences = 1;
    grammar_config_request.random_seed          = 456;
    grammar_config_request.no_repeat_ngram_size = 0;
    grammar_config_request.regex                = "(a[bc]){8}";
    const RequestPrompts prompts{{101, {0, 1, 0, 1}}, {202, {3, 2}}};
    RequestHistories     histories{{101, {prompts.at(101), prompts.at(101)}}, {202, {prompts.at(202)}}};
    auto multi   = makeStream(ResourceContext{}, params.model_config_, 101, prompts.at(101), multi_config);
    auto grammar = makeStream(ResourceContext{}, params.model_config_, 202, prompts.at(202), grammar_config_request);
    PPBatchStreamProcessor                          producer(params.model_config_,
                                    params.pd_sep_config,
                                    ProfilingDebugLoggingConfig{},
                                    CacheConfig{},
                                    params.sp_config,
                                    false);
    auto*                                           delta_wire  = attachTransport(delta);
    auto*                                           full_wire   = attachTransport(full);
    auto*                                           delta_model = installModel<RecordingDraftModel>(delta);
    auto*                                           full_model  = installModel<RecordingDraftModel>(full);
    std::unordered_map<RequestId, int32_t>          cursors;
    const std::vector<std::list<GenerateStreamPtr>> batches{
        {multi, grammar}, {grammar, multi}, {multi}, {multi, grammar}, {grammar, multi}};
    for (size_t round = 0; round < batches.size(); ++round) {
        SCOPED_TRACE(round);
        const StreamGroups groups(batches[round]);
        TensorHolder       holder;
        auto               gathered = producer.gatherExecutionPlan(groups, {}, false, cursors, holder);
        ASSERT_TRUE(gathered.ok()) << gathered.status().ToString();
        const auto& plan = gathered.value();
        const auto  ids  = tensorToVector<RequestId>(plan.sampling_plan.request_ids);

        /** Recreate the reference matcher from the full generated text, independently of incremental updates. */
        if (full.sampling_states_.count(202)) {
            auto input             = std::make_shared<GenerateInput>();
            input->input_ids       = intTensor(prompts.at(202));
            input->generate_config = std::make_shared<GenerateConfig>(grammar_config_request);
            auto processors        = LogitsProcessorFactory::createLogitsProcessors(input, 1, 1, 63);
            ASSERT_TRUE(processors.ok()) << processors.status().ToString();
            const auto& history       = histories.at(202).front();
            const auto  output_length = history.size() - prompts.at(202).size();
            const auto  outputs =
                intTensor(std::vector<int32_t>(history.begin() + prompts.at(202).size(), history.end()))
                    .reshape({1, static_cast<int64_t>(output_length)});
            for (const auto& processor : processors.value()) {
                ASSERT_FALSE(processor->updateStatus(outputs, output_length).has_value());
            }
            full.sampling_states_.at(202).sampling.logits_processors = std::move(processors.value());
        }
        auto reference = fullHistoryPlan(plan, prompts, histories, full);
        auto logits    = torch::full({plan.sampling_plan.sequence_lengths.numel(), 64},
                                  -std::numeric_limits<float>::infinity(),
                                  torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
        logits.narrow(1, 0, 4).copy_(torch::tensor({1.5f, 1.0f, .5f, .25f}, logits.options()));
        delta_model->scripted_logits = logits;
        full_model->scripted_logits  = logits;
        enqueuePlan(*delta_wire, plan);
        enqueuePlan(*full_wire, reference);
        ASSERT_TRUE(delta.process(ScheduleOutput{}).ok());
        delta.waitLastRun();
        ASSERT_TRUE(full.process(ScheduleOutput{}).ok());
        full.waitLastRun();
        const auto actual   = lastResult(*delta_wire);
        const auto expected = lastResult(*full_wire);
        EXPECT_TRUE(torch::equal(actual.new_token_ids, expected.new_token_ids));
        EXPECT_TRUE(torch::equal(actual.new_token_lengths, expected.new_token_lengths));
        for (size_t request = 0; request < ids.size(); ++request) {
            const auto id = ids[request];
            ASSERT_TRUE(actual.request_errors[request].ok()) << actual.request_errors[request].ToString();
            ASSERT_TRUE(expected.request_errors[request].ok()) << expected.request_errors[request].ToString();
            const auto& actual_state   = delta.sampling_states_.at(id);
            const auto& expected_state = full.sampling_states_.at(id);
            EXPECT_EQ(actual_state.token_history, histories.at(id));
            EXPECT_EQ(expected_state.token_history, histories.at(id));
            EXPECT_TRUE(torch::equal(actual_state.sampling.generator.get_state(),
                                     expected_state.sampling.generator.get_state()));
            ASSERT_TRUE(actual.request_outputs[request].all_probs.defined());
            EXPECT_TRUE(torch::allclose(actual.request_outputs[request].all_probs,
                                        expected.request_outputs[request].all_probs));
            if (id == 101) {
                /** Repeated prompt tokens make this a history-sensitive distribution, even on the first round. */
                const auto raw = torch::softmax(logits[0] / multi_config.temperature, -1).cpu();
                EXPECT_FALSE(torch::allclose(actual.request_outputs[request].all_probs[0], raw));
            } else {
                const auto output_length = histories.at(id).front().size() - prompts.at(id).size();
                ASSERT_EQ(actual_state.sampling.logits_processors.size(), 1u);
                EXPECT_EQ(actual_state.sampling.logits_processors[0]->committedOutputLen(),
                          std::optional<int64_t>(output_length + 1));
                EXPECT_EQ(actual_state.sampling.logits_processors[0]->committedOutputLen(),
                          expected_state.sampling.logits_processors[0]->committedOutputLen());
                const auto probabilities = actual.request_outputs[request].all_probs[0];
                EXPECT_EQ(probabilities[3].item<float>(), 0);
                if (output_length % 2 == 0) {
                    EXPECT_FLOAT_EQ(probabilities[0].item<float>(), 1);
                } else {
                    EXPECT_EQ(probabilities[0].item<float>(), 0);
                    EXPECT_GT(probabilities[1].item<float>() + probabilities[2].item<float>(), .99f);
                }
            }
        }
        appendCommittedHistory(actual, histories);
        dispatchSubmittedResult(producer, groups, actual);
        for (const auto& stream : groups.allStreams()) {
            const auto& sequences = histories.at(stream->streamId());
            for (size_t sequence = 0; sequence < sequences.size(); ++sequence) {
                EXPECT_EQ(stream->completeTokenIdsVec(sequence), sequences[sequence]);
            }
        }
    }
}

TEST_F(PPExecutorTest, LastRetirementAllowsRequestIdReuseWithFreshSamplingState) {
    for (bool fake_cleanup : {false, true}) {
        SCOPED_TRACE(fake_cleanup);
        auto       params = makeStageParams(2);
        PPExecutor executor(params, nullptr, false);
        auto*      wire                  = attachTransport(executor);
        auto*      recorded              = installModel<RecordingStageModel>(executor, params.parallelism_config);
        auto       first                 = makePlan(params);
        first.sampling_plan.random_seeds = {123, 456};
        enqueuePlan(*wire, first);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        const auto old_generator = executor.sampling_states_.at(101).sampling.generator;
        auto       old_processor = std::make_shared<RecordingLogitsProcessor>();
        executor.sampling_states_.at(101).sampling.logits_processors = {old_processor};

        /** Both control-only cleanup and a scheduled fake batch must retire state before request IDs are reused. */
        PPExecutionPlan cleanup      = fake_cleanup ? makeFakePlan(params, false) : PPExecutionPlan{};
        cleanup.model_input.skip_run = !fake_cleanup;
        cleanup.finished_request_ids = {101, 202};
        enqueuePlan(*wire, cleanup);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        EXPECT_TRUE(executor.sampling_states_.empty());
        EXPECT_FALSE(executor.stopped_);
        EXPECT_EQ(wire->sent_tensors.size(), fake_cleanup ? 4u : 2u);

        auto second                       = makePlan(params);
        second.sampling_plan.random_seeds = {789, 999};
        enqueuePlan(*wire, second);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        EXPECT_EQ(executor.sampling_states_.at(101).sampling.generator.current_seed(), 789u);
        EXPECT_EQ(executor.sampling_states_.at(202).sampling.generator.current_seed(), 999u);
        EXPECT_NE(executor.sampling_states_.at(101).sampling.generator, old_generator);
        EXPECT_EQ(executor.sampling_states_.at(101).token_history, (std::vector<std::vector<int32_t>>{{1, 2}}));
        EXPECT_TRUE(old_processor->committed_tokens.empty());
        EXPECT_EQ(recorded->inputs.size(), fake_cleanup ? 3u : 2u);
        EXPECT_EQ(wire->sent_tensors.size(), fake_cleanup ? 6u : 4u);
        EXPECT_EQ(tensorToVector<int64_t>(lastResult(*wire).request_ids), (std::vector<int64_t>{101, 202}));
        EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
    }
}

TEST_F(PPExecutorTest, LastUpdatesStatesAtRequestSequenceOffsetsAndPreservesEarlierErrors) {
    auto               params = makeStageParams(2);
    PPExecutor         executor(params, nullptr, false);
    auto               failed        = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 2);
    auto               healthy       = makeStream(ResourceContext{}, params.model_config_, 202, {3, 4}, 2);
    auto               update_failed = makeStream(ResourceContext{}, params.model_config_, 303, {5, 6}, 1);
    auto               unrequested   = makeStream(ResourceContext{}, params.model_config_, 404, {7, 8}, 1);
    const StreamGroups groups({failed, healthy, update_failed, unrequested});
    TensorHolder       holder;
    std::unordered_map<RequestId, int32_t> history_lengths;
    auto                                   execution_plan =
        executor.batch_stream_processor_->gatherExecutionPlan(groups, {}, false, history_lengths, holder);
    ASSERT_TRUE(execution_plan.ok());
    const auto& plan                        = execution_plan->sampling_plan;
    auto        first                       = recordState(executor, 101, 2);
    auto        second                      = recordState(executor, 202, 2);
    auto        third                       = recordState(executor, 303);
    auto        fourth                      = recordState(executor, 404);
    third->update_error                     = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "state update failed");
    auto result                             = makeInitializedResult(plan);
    result.new_token_ids                    = intTensor({0, 0, 20, 21, 30, 40}).reshape({6, 1});
    result.new_token_lengths                = torch::ones({6}, torch::kInt32);
    result.request_outputs[0].cum_log_probs = torch::full({2}, -3.0, torch::kFloat32);
    result.request_outputs[1].cum_log_probs = torch::full({2}, -3.0, torch::kFloat32);
    result.request_outputs[2].cum_log_probs = torch::full({1}, -3.0, torch::kFloat32);
    result.request_errors[0]                = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "sampling failed");
    executor.advanceSamplingStates(execution_plan->sampling_plan, result);
    EXPECT_TRUE(first->committed_tokens.empty());
    ASSERT_EQ(second->committed_tokens.size(), 1u);
    EXPECT_EQ(tensorToVector<int32_t>(second->committed_tokens[0]), (std::vector<int32_t>{20, 21}));
    ASSERT_EQ(third->committed_tokens.size(), 1u);
    EXPECT_EQ(tensorToVector<int32_t>(third->committed_tokens[0]), std::vector<int32_t>{30});
    EXPECT_EQ(result.request_errors[0].code(), ErrorCode::EXECUTION_EXCEPTION);
    EXPECT_TRUE(result.request_errors[1].ok());
    EXPECT_EQ(result.request_errors[2].ToString(), third->update_error->ToString());
    EXPECT_EQ(tensorToVector<float>(executor.sampling_states_.at(101).sampling.cum_log_probs),
              (std::vector<float>{0, 0}));
    EXPECT_EQ(tensorToVector<float>(executor.sampling_states_.at(202).sampling.cum_log_probs),
              (std::vector<float>{-3, -3}));
    EXPECT_EQ(executor.sampling_states_.at(303).sampling.cum_log_probs.item<float>(), 0);
    ASSERT_EQ(fourth->committed_tokens.size(), 1u);
    EXPECT_EQ(tensorToVector<int32_t>(fourth->committed_tokens[0]), std::vector<int32_t>{40});
    EXPECT_TRUE(result.request_errors[3].ok());
    EXPECT_FALSE(result.request_outputs[3].cum_log_probs.defined());
    EXPECT_EQ(executor.sampling_states_.at(404).sampling.cum_log_probs.item<float>(), 0);
}

TEST_F(PPExecutorTest, LastCleansFinishedRequestsBeforeEmptyOrActiveExecution) {
    for (bool empty : {false, true}) {
        SCOPED_TRACE(empty);
        auto       params = makeStageParams(2);
        PPExecutor executor(params, nullptr, false);
        auto*      wire = attachTransport(executor);
        recordState(executor, 101);
        recordState(executor, 202);
        recordState(executor, 303);
        auto  target       = std::make_unique<RecordingStageModel>(params.parallelism_config);
        auto* recorded     = target.get();
        target->on_forward = [&] { EXPECT_EQ(executor.sampling_states_.count(303), 0u); };
        executor.setModel(std::move(target));
        auto plan                 = empty ? PPExecutionPlan{} : makePlan(params, true);
        plan.model_input.skip_run = empty;
        plan.finished_request_ids = {303};
        enqueuePlan(*wire, plan);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        EXPECT_EQ(executor.sampling_states_.count(303), 0u);
        EXPECT_EQ(executor.sampling_states_.count(101), 1u);
        EXPECT_EQ(executor.sampling_states_.count(202), 1u);
        EXPECT_EQ(recorded->inputs.size(), empty ? 0u : 1u);
        EXPECT_EQ(wire->sent_tensors.size(), empty ? 0u : 2u);
    }
}

TEST_F(PPExecutorTest, LastPrefetchesGrammarBeforeTargetForward) {
    std::vector<std::string> vocab;
    for (int i = 0; i < 128; ++i) {
        vocab.emplace_back(1, static_cast<char>(i));
    }
    auto params = makeStageParams(2);
    params.grammar_config.tokenizer_info_json =
        xgrammar::TokenizerInfo(vocab, xgrammar::VocabType::RAW, 128, std::vector<int32_t>{0}).SerializeJSON();
    params.grammar_config.num_workers        = 1;
    params.grammar_config.compile_timeout_ms = 30000;

    PPExecutor executor(params, nullptr, false);
    auto*      wire    = attachTransport(executor);
    auto       backend = LogitsProcessorFactory::grammarBackend();
    ASSERT_NE(backend, nullptr);

    auto compile_entered        = std::make_shared<std::promise<void>>();
    auto compile_entered_future = compile_entered->get_future();
    auto release_compile        = std::make_shared<std::promise<void>>();
    auto release_compile_future = release_compile->get_future().share();
    backend->setCompileFnForTest([compile_entered, release_compile_future](const GrammarKeyCpp&) {
        compile_entered->set_value();
        release_compile_future.wait_for(std::chrono::seconds(5));
        GrammarCompileResult result;
        result.status = absl::InvalidArgumentError("invalid grammar from overlap test");
        return result;
    });

    auto plan                                                    = makePlan(params);
    plan.sampling_plan.logits_processor_configs[0].grammar_type  = "regex";
    plan.sampling_plan.logits_processor_configs[0].grammar_value = "[ab]+";
    auto target         = std::make_unique<RecordingStageModel>(params.parallelism_config);
    target->next_tokens = {7, 8};
    target->on_forward  = [&compile_entered_future, release_compile] {
        EXPECT_EQ(compile_entered_future.wait_for(std::chrono::seconds(2)), std::future_status::ready);
        release_compile->set_value();
    };
    executor.setModel(std::move(target));

    enqueuePlan(*wire, plan);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    const auto result = lastResult(*wire);
    ASSERT_EQ(result.request_errors.size(), 2u);
    EXPECT_EQ(result.request_errors[0].code(), ErrorCode::INVALID_PARAMS);
    EXPECT_TRUE(result.request_errors[1].ok());
    EXPECT_EQ(backend->stats().compile_total, 1);
}

TEST_F(PPExecutorTest, LastRequestErrorsPreserveHealthyExecutionAndStillSendResults) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP}) {
        for (const std::string phase : {"initialize", "sample", "update"}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", phase=" << phase);
            auto       params  = makeStageParams(2, type);
            auto       propose = makeMtpProposeParams(params);
            PPExecutor executor(
                params, nullptr, false, nullptr, nullptr, type == SP_TYPE_NONE ? nullptr : propose.get());
            auto* wire          = attachTransport(executor);
            auto  plan          = makePlan(params);
            auto  target        = std::make_unique<RecordingDraftModel>();
            target->next_tokens = {7, 8};
            executor.setModel(std::move(target));
            RecordingDraftModel* recorded_draft = nullptr;
            if (type != SP_TYPE_NONE) {
                auto draft            = std::make_unique<RecordingDraftModel>();
                recorded_draft        = draft.get();
                executor.draft_model_ = std::move(draft);
            }
            auto                                      healthy = recordState(executor, 202);
            std::shared_ptr<RecordingLogitsProcessor> failed;
            if (phase == "initialize") {
                /** A legal grammar configuration cannot initialize on a tail without its backend. */
                plan.sampling_plan.logits_processor_configs[0].grammar_type  = "regex";
                plan.sampling_plan.logits_processor_configs[0].grammar_value = "[ab]+";
                ASSERT_EQ(LogitsProcessorFactory::grammarBackend(), nullptr);
            } else {
                failed = recordState(executor, 101);
                if (phase == "sample") {
                    failed->process_error = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "processor failed");
                } else {
                    failed->update_error = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "state update failed");
                    failed->on_update    = [&] {
                        if (recorded_draft) {
                            EXPECT_EQ(recorded_draft->inputs.size(), 3u);
                        }
                    };
                }
            }
            enqueuePlan(*wire, plan);
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            executor.waitLastRun();
            ASSERT_EQ(wire->sent_tensors.size(), 2u);
            const auto result = lastResult(*wire);
            ASSERT_EQ(result.request_errors.size(), 2u);
            EXPECT_EQ(result.request_errors[0].code(),
                      phase == "initialize" ? ErrorCode::INVALID_PARAMS :
                      phase == "sample"     ? ErrorCode::EXECUTION_EXCEPTION :
                                              ErrorCode::UNKNOWN_ERROR);
            EXPECT_TRUE(result.request_errors[1].ok());
            ASSERT_EQ(healthy->committed_tokens.size(), 1u);
            EXPECT_EQ(tensorToVector<int32_t>(healthy->committed_tokens[0]), std::vector<int32_t>{8});
            if (failed) {
                EXPECT_EQ(failed->committed_tokens.size(), phase == "update" ? 1u : 0u);
            }
            if (recorded_draft) {
                ASSERT_EQ(recorded_draft->inputs.size(), 3u);
                EXPECT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{2, 3}));
                EXPECT_EQ(tensorToVector<int32_t>(recorded_draft->inputs[0].combo_tokens),
                          (std::vector<int32_t>{2, 7, 4, 5, 8}));
            }
        }
    }
}

TEST_F(PPExecutorTest, LastSamplingKeepsRawOutputsUntilResultAssembly) {
    for (bool verify : {false, true}) {
        for (bool all_failed : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "verify=" << verify << ", all_failed=" << all_failed);
            auto       params  = makeStageParams(2, SP_TYPE_MTP);
            auto       propose = makeMtpProposeParams(params);
            PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
            auto       plan = makePlan(params, verify);
            for (int row = all_failed ? 0 : 1; row < 2; ++row) {
                plan.sampling_plan.logits_processor_configs[row].grammar_type = "unsupported";
            }
            RecordingDraftModel target;
            target.next_tokens =
                verify ? std::vector<int32_t>{11, 40, 13, 14, 21, 22, 23, 24} : std::vector<int32_t>{7, 8};
            const auto model_output = target.forward(plan.model_input);
            auto       sampling     = executor.sampleTokens(plan, model_output);
            EXPECT_TRUE(sampling.sampler_output.token_ids.is_cuda());
            EXPECT_TRUE(sampling.sampler_output.success.is_cuda());
            if (verify) {
                EXPECT_TRUE(sampling.verify_output.accept_tokens.is_cuda());
            }
            PPExecutionResult result;
            auto              pending_result =
                executor.batch_stream_processor_->submitExecutionResult(plan, model_output, sampling, {});
            cuda_graph::graphGetCurrentStream().synchronize();
            executor.batch_stream_processor_->finishExecutionResult(plan, pending_result);
            result              = std::move(pending_result.result);
            const auto expected = verify ? sampling.verify_output.accept_tokens.cpu() :
                                           sampling.sampler_output.token_ids.slice(1, -1).cpu();
            EXPECT_TRUE(torch::equal(result.new_token_ids, expected));
            ASSERT_EQ(result.request_errors.size(), 2u);
            for (int row = 0; row < 2; ++row) {
                EXPECT_EQ(result.request_errors[row].hasError(), all_failed || row == 1);
                if (all_failed || row == 1) {
                    EXPECT_EQ(result.request_errors[row].code(), ErrorCode::INVALID_PARAMS);
                }
            }
        }
    }
}

TEST_F(PPExecutorTest, LastOrdinaryAllFailedRequestsStillSendTheirErrors) {
    auto       params = makeStageParams(2);
    PPExecutor executor(params, nullptr, false);
    auto*      wire = attachTransport(executor);
    enqueuePlan(*wire, makePlan(params));
    executor.setModel(std::make_unique<RecordingDraftModel>());
    const ErrorInfo error(ErrorCode::EXECUTION_EXCEPTION, "processor failed");
    auto            first  = recordState(executor, 101);
    auto            second = recordState(executor, 202);
    first->process_error   = error;
    second->process_error  = error;
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    ASSERT_EQ(wire->sent_tensors.size(), 2u);
    EXPECT_EQ(wire->sent_groups, (std::vector<std::string>{kPPResultGroupName, kPPResultGroupName}));
    const auto result = lastResult(*wire);
    ASSERT_EQ(result.request_errors.size(), 2u);
    EXPECT_GT(result.sample_input_us, 0);
    for (const auto& returned : result.request_errors) {
        EXPECT_EQ(returned.ToString(), error.ToString());
    }
    EXPECT_TRUE(first->committed_tokens.empty());
    EXPECT_TRUE(second->committed_tokens.empty());
}

TEST_F(PPExecutorTest, LastShutdownPlanCleansFinishedStatesWithoutExecutionOrResult) {
    auto       params = makeStageParams(2);
    PPExecutor executor(params, nullptr, false);
    auto*      wire     = attachTransport(executor);
    auto*      recorded = installModel<RecordingStageModel>(executor, params.parallelism_config);
    recordState(executor, 101);
    auto plan                 = makeShutdownPlan();
    plan.finished_request_ids = {101};
    enqueuePlan(*wire, plan);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    EXPECT_TRUE(recorded->inputs.empty());
    EXPECT_TRUE(executor.stopped_);
    EXPECT_TRUE(executor.sampling_states_.empty());
    EXPECT_TRUE(wire->sent_tensors.empty());
}

/** Receive the next batch early, but wait for CPU state updates and send tickets before its forward. */
TEST_F(PPExecutorTest, LastReceivesNextBatchBeforeCpuResultAndTicketRegistrationComplete) {
    for (bool block_send : {false, true}) {
        SCOPED_TRACE(block_send);
        ResultTaskGate gate;
        auto           params = makeStageParams(2);
        PPExecutor     executor(params, nullptr, false);
        auto*          wire            = attachTransport(executor);
        auto*          model           = installModel<RecordingStageModel>(executor, params.parallelism_config);
        auto           state           = recordState(executor, 101);
        auto           first_plan      = makePlan(params);
        auto           next_plan       = makePlan(params);
        next_plan.finished_request_ids = {101, 202};
        enqueuePlan(*wire, first_plan);
        enqueuePlan(*wire, next_plan);

        std::atomic<int>  forwards{0};
        std::atomic<int>  releases{0};
        std::atomic<int>  send_waits{0};
        std::atomic<bool> first{true};
        model->on_release = [&] { ++releases; };
        model->on_forward = [&] {
            if (++forwards == 2) {
                EXPECT_EQ(state->committed_tokens.size(), 1u);
                EXPECT_EQ(executor.sampling_states_.count(101), 0u);
            }
        };
        state->on_update = [&] {
            if (!block_send && first.exchange(false)) {
                gate.wait();
            }
        };
        wire->on_send = [&](const torch::Tensor& tensor) {
            /** Block between size and payload sends to expose partially registered result tickets. */
            if (block_send && tensor.scalar_type() == torch::kUInt8 && first.exchange(false)) {
                gate.wait();
            }
        };
        wire->on_send_wait    = [&](const torch::Tensor&) { ++send_waits; };
        const auto first_slot = executor.current_slot_;
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        const bool entered = gate.waitUntilEntered();
        if (!entered) {
            gate.release();
            executor.waitLastRun();
        }
        ASSERT_TRUE(entered);
        EXPECT_TRUE(executor.last_compute_done_.query());
        EXPECT_EQ(executor.current_slot_, (first_slot + 1) % executor.slots_.size());
        EXPECT_EQ(executor.slots_[first_slot].execution_result_sends.size(), block_send ? 1u : 0u);

        std::promise<void> received;
        auto               receive_done = received.get_future();
        wire->on_receive                = [&](const torch::Tensor& tensor) {
            if (tensor.is_cuda()) {
                received.set_value();
            }
        };
        const auto stream = cuda_graph::graphGetCurrentStream();
        auto       next   = std::async(std::launch::async, [&] {
            cuda_graph::setDevice(static_cast<int>(stream.device_index()));
            cuda_graph::GraphStreamGuard stream_guard(stream);
            c10::InferenceMode           inference_guard(true);
            return executor.process(ScheduleOutput{});
        });
        EXPECT_EQ(receive_done.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_EQ(next.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
        EXPECT_EQ(forwards.load(), 1);
        EXPECT_EQ(releases.load(), 1);
        {
            std::lock_guard<std::mutex> lock(executor.result_send_mutex_);
            EXPECT_TRUE(executor.result_send_task_.has_value());
            if (executor.result_send_task_) {
                EXPECT_EQ(executor.result_send_task_->slot, first_slot);
            }
        }
        gate.release();
        ASSERT_TRUE(next.get().ok());
        executor.waitLastRun();
        EXPECT_FALSE(gate.timedOut());
        EXPECT_EQ(forwards.load(), 2);
        EXPECT_EQ(releases.load(), 2);
        ASSERT_EQ(wire->sent_tensors.size(), 4u);
        EXPECT_EQ(executor.slots_[first_slot].execution_result_sends.size(), 2u);
        EXPECT_EQ(executor.slots_[(first_slot + 1) % executor.slots_.size()].execution_result_sends.size(), 2u);
        EXPECT_EQ(send_waits.load(), 0);

        /** Empty rounds wait for CPU results; only slot reuse waits for network sends. */
        PPExecutionPlan empty;
        empty.model_input.skip_run = true;
        for (size_t round = 2; round <= executor.slots_.size(); ++round) {
            enqueuePlan(*wire, empty);
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        }
        EXPECT_TRUE(executor.slots_[first_slot].execution_result_sends.empty());
        EXPECT_EQ(send_waits.load(), 2);
        enqueuePlan(*wire, makeShutdownPlan());
        ASSERT_TRUE(executor.finish().ok());
        EXPECT_EQ(send_waits.load(), 4);
        expectSlotsDrained(executor);
    }
}

TEST_F(PPExecutorTest, LastEmptyAndShutdownPlansWaitForCpuResultBeforeRetiringState) {
    for (bool shutdown : {false, true}) {
        SCOPED_TRACE(shutdown);
        ResultTaskGate gate;
        auto           params = makeStageParams(2);
        PPExecutor     executor(params, nullptr, false);
        auto*          wire  = attachTransport(executor);
        auto*          model = installModel<RecordingStageModel>(executor, params.parallelism_config);
        auto           state = recordState(executor, 101);
        state->on_update     = [&] { gate.wait(); };
        enqueuePlan(*wire, makePlan(params));
        PPExecutionPlan empty;
        empty.model_input.skip_run = true;
        empty.model_input.shutdown = shutdown;
        empty.finished_request_ids = {101, 202};
        enqueuePlan(*wire, empty);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        const bool entered = gate.waitUntilEntered();
        if (!entered) {
            gate.release();
            executor.waitLastRun();
        }
        ASSERT_TRUE(entered);

        std::promise<void> received;
        auto               receive_done = received.get_future();
        wire->on_wait                   = [&](const torch::Tensor& tensor) {
            if (tensor.scalar_type() == torch::kUInt8) {
                received.set_value();
            }
        };
        const auto stream = cuda_graph::graphGetCurrentStream();
        auto       finish = std::async(std::launch::async, [&] {
            cuda_graph::setDevice(static_cast<int>(stream.device_index()));
            cuda_graph::GraphStreamGuard stream_guard(stream);
            c10::InferenceMode           inference_guard(true);
            return shutdown ? executor.finish() : executor.process(ScheduleOutput{});
        });
        EXPECT_EQ(receive_done.wait_for(std::chrono::seconds(5)), std::future_status::ready);
        EXPECT_EQ(finish.wait_for(std::chrono::milliseconds(200)), std::future_status::timeout);
        gate.release();
        ASSERT_TRUE(finish.get().ok());
        EXPECT_FALSE(gate.timedOut());
        EXPECT_EQ(state->committed_tokens.size(), 1u);
        EXPECT_TRUE(executor.sampling_states_.empty());
        EXPECT_EQ(model->inputs.size(), 1u);
        EXPECT_EQ(wire->sent_tensors.size(), 2u);
        EXPECT_EQ(executor.result_send_thread_.joinable(), !shutdown);
        if (shutdown) {
            expectSlotsDrained(executor);
        }
    }
}

/** Last-stage draft execution: PD prefill, verification, failed rows and hidden-state handoff. */
TEST_F(PPExecutorTpTest, LastProcessReturnsBeforeNonRootAndPlaceholderGpuWorkCompletes) {
    for (int rank : {0, 1}) {
        for (const std::string phase : {"ordinary", "prefill_only", "fake"}) {
            if (rank == 0 && phase == "ordinary") {
                continue;
            }
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << ", phase=" << phase);
            auto       params = makeTpStageParams(2, rank, SP_TYPE_NONE);
            PPExecutor executor(params, nullptr, false);
            auto*      wire = attachTransport(executor);
            auto       plan =
                phase == "fake" ? makeFakePlan(params, false) : makePlan(params, false, phase == "prefill_only");
            enqueuePlan(*wire, plan, rank != 0);

            std::unique_ptr<CudaStreamGate> gate;
            std::promise<CudaStreamGate*>   submitted;
            auto                            pending = submitted.get_future();
            std::promise<void>              returned;
            std::promise<void>              waited;
            auto                            wait_finished = waited.get_future();
            auto                            finished      = returned.get_future();
            auto                            completion    = cuda_graph::makeGraphEvent();
            const auto producer = rank != 0 || phase == "prefill_only" ? cuda_graph::graphGetStreamFromPool(false) :
                                                                         cuda_graph::graphGetCurrentStream();
            completion.record(producer);
            producer.synchronize();
            auto model    = std::make_unique<PendingForwardModel>();
            model->submit = [&] {
                gate = std::make_unique<CudaStreamGate>(producer);
                completion.record(producer);
                completion.block(cuda_graph::graphGetCurrentStream());
                submitted.set_value(gate.get());
            };
            executor.setModel(std::move(model));
            wire->on_send                 = [&](const torch::Tensor&) { EXPECT_TRUE(completion.query()); };
            auto       release            = std::async(std::launch::async, [&] {
                if (pending.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                    return false;
                }
                auto*      active  = pending.get();
                const bool entered = active->waitUntilEntered();
                const bool submitted_without_wait =
                    finished.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
                const bool blocked =
                    wait_finished.wait_for(std::chrono::milliseconds(200)) == std::future_status::timeout;
                active->release();
                return entered && submitted_without_wait && blocked;
            });
            const auto status             = executor.process(ScheduleOutput{});
            const bool complete_on_return = completion.query();
            returned.set_value();
            executor.waitLastRun();
            waited.set_value();
            EXPECT_TRUE(release.get());
            ASSERT_TRUE(status.ok());
            EXPECT_FALSE(complete_on_return);
            EXPECT_TRUE(completion.query());
            ASSERT_NE(gate, nullptr);
            EXPECT_FALSE(gate->timedOut());
            EXPECT_EQ(wire->sent_tensors.size(), rank == 0 ? 2u : 0u);
            EXPECT_TRUE(executor.sampling_states_.empty());
        }
    }
}

TEST_F(PPExecutorTest, ResultSubmissionDoesNotWaitForTargetGpuOutputs) {
    for (bool verify : {false, true}) {
        SCOPED_TRACE(verify);
        auto       params  = makeStageParams(2, verify ? SP_TYPE_MTP : SP_TYPE_NONE, 2);
        auto       propose = verify ? makeMtpProposeParams(params) : nullptr;
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto       plan   = makePlan(params, verify);
        const auto stream = cuda_graph::graphGetCurrentStream();
        const auto expected_tokens =
            verify ? intTensor({11, 12, 14, 21, 25, 0}).reshape({2, 3}) : intTensor({1, 7, 3, 8}).reshape({2, 2});
        const auto       tokens_gpu  = expected_tokens.cuda();
        const auto       lengths_gpu = intTensor({3, 2}).cuda();
        PPSamplingOutput sampling;
        sampling.request_errors.assign(2, ErrorInfo::OkStatus());
        sampling.sampler_output.success =
            torch::zeros({verify ? 6 : 2}, torch::TensorOptions(torch::kBool).device(torch::kCUDA));
        GptModelOutputs model_output;
        if (!verify) {
            plan.output_config.return_logits        = true;
            plan.output_config.return_hidden_states = true;
            plan.output_config.return_cum_log_probs = true;
            auto& requested                         = plan.output_config.requests[0];
            requested.return_logits                 = true;
            requested.return_hidden_states          = true;
            requested.return_cum_log_probs          = true;
            const auto options                      = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
            model_output.logits                     = torch::full({2, 4}, 9.0f, options);
            model_output.hidden_states              = torch::full({2, 3}, 3.0f, options);
            sampling.sampler_output.cum_log_probs   = torch::full({2}, -2.0f, options);
        }
        auto& tokens = verify ? sampling.verify_output.accept_tokens : sampling.sampler_output.token_ids;
        tokens       = torch::zeros_like(tokens_gpu);
        if (verify) {
            sampling.verify_output.accept_len = torch::zeros_like(lengths_gpu);
            sampling.verify_output.accept_tokens_cpu =
                torch::empty_like(expected_tokens, expected_tokens.options().pinned_memory(true));
            sampling.verify_output.accept_len_cpu =
                torch::empty({2}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
            sampling.verify_output.accept_tokens_cpu.copy_(tokens, true);
            sampling.verify_output.accept_len_cpu.copy_(sampling.verify_output.accept_len, true);
        }
        /** Warm up producers before holding them pending; the result must read their later values. */
        tokens.copy_(tokens_gpu);
        sampling.sampler_output.success.fill_(true);
        auto completion = cuda_graph::makeGraphEvent();
        completion.record(stream);
        stream.synchronize();
        tokens.zero_();
        sampling.sampler_output.success.zero_();
        if (!verify) {
            model_output.logits.zero_();
            model_output.hidden_states.zero_();
            sampling.sampler_output.cum_log_probs.zero_();
        }
        {
            auto warm_result =
                executor.batch_stream_processor_->submitExecutionResult(plan, model_output, sampling, {});
            stream.synchronize();
        }
        CudaStreamGate gate(stream);
        ASSERT_TRUE(gate.waitUntilEntered());
        tokens.copy_(tokens_gpu);
        sampling.sampler_output.success.fill_(true);
        if (verify) {
            sampling.verify_output.accept_len.copy_(lengths_gpu);
            sampling.verify_output.accept_tokens_cpu.copy_(tokens, true);
            sampling.verify_output.accept_len_cpu.copy_(sampling.verify_output.accept_len, true);
            sampling.verify_output.transfer_done_event->record(stream);
        } else {
            model_output.logits.fill_(9);
            model_output.hidden_states.fill_(3);
            sampling.sampler_output.cum_log_probs.fill_(-2);
        }
        completion.record(stream);
        std::promise<void> returned;
        auto               finished = returned.get_future();
        auto               release  = std::async(std::launch::async, [&] {
            const bool submitted = finished.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
            gate.release();
            return submitted;
        });
        PPExecutionResult  result;
        auto pending_result = executor.batch_stream_processor_->submitExecutionResult(plan, model_output, sampling, {});
        executor.last_compute_done_.record(stream);
        EXPECT_TRUE(pending_result.success.is_pinned());
        EXPECT_TRUE(pending_result.result.new_token_ids.is_pinned());
        if (!verify) {
            const auto& requested = pending_result.result.request_outputs[0];
            EXPECT_TRUE(requested.logits.is_pinned());
            EXPECT_TRUE(requested.hidden_states.is_pinned());
            EXPECT_TRUE(requested.cum_log_probs.is_pinned());
        }
        const bool complete_on_return = completion.query();
        returned.set_value();
        EXPECT_TRUE(release.get());
        EXPECT_FALSE(complete_on_return);
        executor.last_compute_done_.synchronize();
        executor.batch_stream_processor_->finishExecutionResult(plan, pending_result);
        result = std::move(pending_result.result);
        EXPECT_FALSE(gate.timedOut());
        EXPECT_TRUE(torch::equal(result.new_token_ids, verify ? expected_tokens : expected_tokens.narrow(1, 1, 1)));
        EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths),
                  verify ? (std::vector<int32_t>{3, 2}) : (std::vector<int32_t>{1, 1}));
        EXPECT_TRUE(result.request_errors[0].ok());
        EXPECT_TRUE(result.request_errors[1].ok());
        EXPECT_FALSE(result.propose_token_ids.defined());
        if (!verify) {
            const auto& requested = result.request_outputs[0];
            EXPECT_TRUE(torch::equal(requested.logits, torch::full({1, 4}, 9.0f)));
            EXPECT_TRUE(torch::equal(requested.hidden_states, torch::full({1, 3}, 3.0f)));
            EXPECT_TRUE(torch::equal(requested.cum_log_probs, torch::full({1}, -2.0f)));
            const auto& unrequested = result.request_outputs[1];
            EXPECT_FALSE(unrequested.logits.defined());
            EXPECT_FALSE(unrequested.hidden_states.defined());
            EXPECT_FALSE(unrequested.cum_log_probs.defined());
        }
    }
}

TEST_F(PPExecutorTest, ResultEventCoversFakeAndMiddleWorkOnAnotherStream) {
    for (int mode : {0, 1, 2}) {
        SCOPED_TRACE(mode);
        auto       params  = makeStageParams(2, SP_TYPE_MTP, 2);
        auto       propose = makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto       plan       = mode == 2 ? makeChunkPlan(params, 0) : makeFakePlan(params, mode == 1);
        auto       sampling   = executor.sampleTokens(plan, {});
        const auto producer   = cuda_graph::graphGetStreamFromPool(false);
        auto       completion = cuda_graph::makeGraphEvent();
        completion.record(producer);
        producer.synchronize();
        CudaStreamGate gate(producer);
        ASSERT_TRUE(gate.waitUntilEntered());
        completion.record(producer);
        std::promise<void> returned;
        auto finished = returned.get_future();
        auto release = std::async(std::launch::async, [&] {
            const bool returned_early = finished.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
            gate.release();
            return returned_early;
        });
        const auto stream = cuda_graph::graphGetCurrentStream();
        completion.block(stream);
        auto pending = executor.batch_stream_processor_->submitExecutionResult(plan, {}, sampling, {});
        executor.last_compute_done_.record(stream);
        const bool complete_on_return = executor.last_compute_done_.query();
        returned.set_value();
        EXPECT_TRUE(release.get());
        EXPECT_FALSE(complete_on_return);
        executor.last_compute_done_.synchronize();
        executor.batch_stream_processor_->finishExecutionResult(plan, pending);
        const auto& result = pending.result;
        EXPECT_FALSE(gate.timedOut());
        if (mode == 2) {
            EXPECT_FALSE(result.new_token_ids.defined());
            EXPECT_FALSE(result.new_token_lengths.defined());
        } else {
            const int width = mode == 1 ? 3 : 1;
            EXPECT_TRUE(torch::equal(result.new_token_ids, torch::zeros({1, width}, torch::kInt32)));
            EXPECT_EQ(result.new_token_lengths.item<int32_t>(), width);
        }
        EXPECT_TRUE(executor.sampling_states_.empty());
        EXPECT_TRUE(result.request_errors[0].ok());
    }
}

TEST_F(PPExecutorTest, ResultEventCoversDraftOutputsAfterAcceptedTokenTransfer) {
    for (bool verify : {false, true}) {
        SCOPED_TRACE(verify);
        auto params                    = makeStageParams(2, SP_TYPE_MTP, 2);
        params.pd_sep_config.role_type = verify ? RoleType::PDFUSION : RoleType::PREFILL;
        auto             propose       = makeMtpProposeParams(params);
        PPExecutor       executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto             plan   = makePlan(params, verify);
        const auto       stream = cuda_graph::graphGetCurrentStream();
        PPSamplingOutput sampling;
        sampling.request_errors.assign(2, ErrorInfo::OkStatus());
        sampling.sampler_output.success =
            torch::ones({verify ? 6 : 2}, torch::TensorOptions(torch::kBool).device(torch::kCUDA));
        if (verify) {
            sampling.verify_output.accept_tokens     = intTensor({11, 12, 14, 21, 25, 0}).reshape({2, 3}).cuda();
            sampling.verify_output.accept_len        = intTensor({3, 2}).cuda();
            sampling.verify_output.accept_tokens_cpu = sampling.verify_output.accept_tokens.to(torch::kCPU, true);
            sampling.verify_output.accept_len_cpu    = sampling.verify_output.accept_len.to(torch::kCPU, true);
            sampling.verify_output.transfer_done_event->record(stream);
        } else {
            sampling.sampler_output.token_ids = intTensor({1, 7, 3, 8}).reshape({2, 2}).cuda();
        }
        const int     width = verify ? 2 : 1;
        PPDraftOutput draft;
        draft.proposals.token_ids = torch::zeros({2, width}, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
        if (!verify) {
            draft.proposals.all_probs =
                torch::zeros({2, 1, 64}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
            draft.hidden_states = torch::zeros({2, 4}, draft.proposals.all_probs.options());
        }
        /** Initialize kernels and events before blocking the stream to avoid CUDA lazy-init waits. */
        draft.proposals.token_ids.fill_(0);
        if (!verify) {
            draft.proposals.all_probs.select(2, 17).fill_(0);
            draft.hidden_states.fill_(0);
        }
        auto completion = cuda_graph::makeGraphEvent();
        completion.record(stream);
        stream.synchronize();
        {
            auto warm_result = executor.batch_stream_processor_->submitExecutionResult(plan, {}, sampling, draft);
            stream.synchronize();
        }
        if (verify) {
            ASSERT_TRUE(sampling.verify_output.transfer_done_event->query());
        }
        CudaStreamGate gate(stream);
        ASSERT_TRUE(gate.waitUntilEntered());
        draft.proposals.token_ids.fill_(17);
        if (!verify) {
            draft.proposals.all_probs.select(2, 17).fill_(1);
            draft.hidden_states.fill_(3);
        }
        completion.record(stream);
        std::promise<void> returned;
        auto               finished = returned.get_future();
        auto               release  = std::async(std::launch::async, [&] {
            const bool submitted = finished.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
            gate.release();
            return submitted;
        });
        PPExecutionResult  result;
        auto pending_result = executor.batch_stream_processor_->submitExecutionResult(plan, {}, sampling, draft);
        executor.last_compute_done_.record(stream);
        EXPECT_TRUE(pending_result.success.is_pinned());
        EXPECT_TRUE(pending_result.result.new_token_ids.is_pinned());
        const bool complete_on_return = completion.query();
        returned.set_value();
        EXPECT_TRUE(release.get());
        EXPECT_FALSE(complete_on_return);
        executor.last_compute_done_.synchronize();
        executor.batch_stream_processor_->finishExecutionResult(plan, pending_result);
        result = std::move(pending_result.result);
        EXPECT_FALSE(gate.timedOut());
        EXPECT_TRUE(torch::equal(result.propose_token_ids, torch::full({2, width}, 17, torch::kInt32)));
        EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths),
                  verify ? (std::vector<int32_t>{3, 2}) : (std::vector<int32_t>{1, 1}));
        EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids),
                  verify ? (std::vector<int32_t>{11, 12, 14, 21, 25, 0}) : (std::vector<int32_t>{7, 8}));
        if (!verify) {
            EXPECT_TRUE(result.propose_hidden_states.device().is_cpu());
            EXPECT_TRUE(torch::equal(result.propose_hidden_states, torch::full({2, 4}, 3.0f)));
            EXPECT_TRUE(result.propose_all_probs.device().is_cpu());
            EXPECT_EQ(result.propose_all_probs.select(2, 17).sum().item<float>(), 2);
            EXPECT_EQ(result.propose_all_probs.sum().item<float>(), 2);
        }
    }
}

TEST_F(PPExecutorTest, LastPrefillOnlyRunsNormalDraftWorkOnRealKvWithoutTargetSampling) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
            for (int dp : {1, 2}) {
                for (int width : {1, 3}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "type=" << type << ", role=" << role << ", dp=" << dp << ", K=" << width);
                    auto params                       = makeStageParams(2, type, width);
                    params.pd_sep_config.role_type    = role;
                    params.parallelism_config.dp_size = dp;
                    params.parallelism_config.world_size *= dp;
                    params.parallelism_config.world_rank *= dp;
                    auto       propose = type == SP_TYPE_NONE ? nullptr : makeMtpProposeParams(params);
                    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                    auto*      wire                           = attachTransport(executor);
                    auto       plan                           = makePlan(params, false, true);
                    plan.model_input.kv_cache_group_tags      = {"full"};
                    plan.model_input.kv_cache_block_id        = intTensor({5, 6, 7, 8}).reshape({1, 2, 2});
                    plan.model_input.kv_cache_kernel_block_id = plan.model_input.kv_cache_block_id.clone();
                    enqueuePlan(*wire, plan);
                    auto* target = installModel<RecordingDraftModel>(executor);
                    auto* drafts = installDraftModel(executor, type, width);
                    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                    executor.waitLastRun();
                    ASSERT_EQ(target->inputs.size(), 1u);
                    EXPECT_TRUE(target->inputs[0].skip_lm_head);
                    EXPECT_TRUE(executor.sampling_states_.empty());
                    EXPECT_TRUE(executor.dspark_q_.empty());
                    ASSERT_EQ(wire->sent_tensors.size(), 2u);
                    const auto result = lastResult(*wire);
                    EXPECT_EQ(result.new_token_ids.sizes().vec(), (std::vector<int64_t>{2, 1}));
                    EXPECT_EQ(result.new_token_ids.count_nonzero().item<int64_t>(), 0);
                    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{1, 1}));
                    if (type == SP_TYPE_NONE) {
                        EXPECT_FALSE(result.propose_all_probs.defined());
                        continue;
                    }
                    const size_t count = dp == 1                   ? 0 :
                                         role == RoleType::PREFILL ? 1 :
                                         type == SP_TYPE_DSPARK    ? 2 :
                                                                     width;
                    ASSERT_EQ(drafts->size(), count);
                    if (count == 0) {
                        EXPECT_TRUE(target->hidden_requests.empty());
                        EXPECT_FALSE(result.propose_all_probs.defined());
                        continue;
                    }
                    EXPECT_EQ(result.propose_all_probs.defined(), type != SP_TYPE_DSPARK && role == RoleType::PREFILL);
                    const auto& first = drafts->front();
                    EXPECT_TRUE(torch::equal(first.kv_cache_block_id.cpu(), plan.model_input.kv_cache_block_id));
                    EXPECT_TRUE(torch::equal(first.last_hidden_states, target->hidden_buffer));
                    EXPECT_EQ(tensorToVector<int32_t>(first.combo_tokens),
                              type == SP_TYPE_DSPARK ? (std::vector<int32_t>{1, 2, 3, 4, 5}) :
                                                       (std::vector<int32_t>{2, 0, 4, 5, 0}));
                    for (size_t step = 0; step < count; ++step) {
                        const auto& input = drafts->at(step);
                        EXPECT_FALSE(input.skip_lm_head);
                        EXPECT_FALSE(input.pd_separation);
                        EXPECT_FALSE(input.is_fake_stream);
                        EXPECT_EQ(input.input_lengths.numel(), 2);
                        EXPECT_EQ(input.kv_cache_group_tags, plan.model_input.kv_cache_group_tags);
                        EXPECT_TRUE(torch::equal(input.kv_cache_block_id.cpu(), plan.model_input.kv_cache_block_id));
                        EXPECT_TRUE(torch::equal(input.kv_cache_kernel_block_id.cpu(),
                                                 plan.model_input.kv_cache_kernel_block_id));
                        if (step == 0) {
                            continue;
                        }
                        EXPECT_FALSE(input.request_id.defined());
                        if (type == SP_TYPE_DSPARK) {
                            EXPECT_EQ(tensorToVector<int32_t>(input.prefix_lengths), (std::vector<int32_t>{2, 3}));
                            EXPECT_EQ(tensorToVector<int32_t>(input.input_lengths),
                                      (std::vector<int32_t>{width, width}));
                        } else {
                            EXPECT_EQ(
                                tensorToVector<int32_t>(input.sequence_lengths),
                                (std::vector<int32_t>{static_cast<int32_t>(step + 1), static_cast<int32_t>(step + 2)}));
                            EXPECT_EQ(input.last_hidden_states.sizes().vec(), (std::vector<int64_t>{2, 4}));
                            const auto first_token = static_cast<int32_t>(10 + 2 * (step - 1));
                            EXPECT_EQ(tensorToVector<int32_t>(input.combo_tokens),
                                      (std::vector<int32_t>{first_token, first_token + 1}));
                        }
                    }
                }
            }
        }
    }
}

TEST_F(PPExecutorTest, LastPrefillProducesOnlyTheDraftWorkRequiredByItsRole) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
            for (int width : {1, 3}) {
                SCOPED_TRACE(::testing::Message() << "type=" << type << ", role=" << role << ", K=" << width);
                auto params                    = makeStageParams(2, type, width);
                params.pd_sep_config.role_type = role;
                auto       propose             = makeMtpProposeParams(params);
                PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                auto*      wire = attachTransport(executor);
                const auto plan = makePlan(params);
                enqueuePlan(*wire, plan);
                auto  target          = std::make_unique<RecordingCPTargetModel>(false, 1);
                auto* recorded_target = target.get();
                target->next_tokens   = {7, 8};
                executor.setModel(std::move(target));
                bool  profiling    = false;
                auto* draft_inputs = installDraftModel(executor, type, width, [&] { EXPECT_TRUE(profiling); });
                const int offset = type == SP_TYPE_EAGLE ? 17 : 0;
                if (offset) {
                    auto mapping = (torch::arange(64, torch::TensorOptions(torch::kLong).device(torch::kCUDA)) + offset)
                                       .remainder(64);
                    executor.fast_topk_sampler_ = std::make_unique<speculative::FastTopKSampler>(mapping);
                }
                executor.profile_step_start_  = [&] { profiling = true; };
                executor.profile_step_finish_ = [&] {
                    EXPECT_TRUE(profiling);
                    EXPECT_FALSE(draft_inputs->empty());
                    EXPECT_TRUE(wire->sent_tensors.empty());
                    profiling = false;
                };
                recorded_target->on_forward = [&] { EXPECT_TRUE(profiling); };
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                executor.waitLastRun();
                EXPECT_FALSE(profiling);
                ASSERT_EQ(wire->sent_tensors.size(), 2u);
                const auto result = lastResult(*wire);
                EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids), (std::vector<int32_t>{7, 8}));
                EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{1, 1}));
                const bool commit_only = type == SP_TYPE_DSPARK && role == RoleType::PREFILL;
                const int count = role == RoleType::PREFILL ? 1 : width;
                ASSERT_EQ(draft_inputs->size(), type == SP_TYPE_DSPARK ? (commit_only ? 1u : 2u) : count);
                const auto& first = draft_inputs->front();
                EXPECT_TRUE(torch::equal(first.last_hidden_states, recorded_target->hidden_buffer));
                EXPECT_TRUE(torch::equal(first.request_id, plan.model_input.request_id));
                if (type == SP_TYPE_DSPARK) {
                    EXPECT_TRUE(first.last_hidden_states.defined());
                    EXPECT_TRUE(torch::equal(first.combo_tokens, plan.model_input.combo_tokens));
                    if (!commit_only) {
                        const auto& next = draft_inputs->back();
                        EXPECT_FALSE(next.last_hidden_states.defined());
                        EXPECT_EQ(tensorToVector<int32_t>(next.prefix_lengths), (std::vector<int32_t>{2, 3}));
                        EXPECT_FALSE(next.request_id.defined());
                        EXPECT_FALSE(next.last_hidden_states.defined());
                    }
                } else {
                    EXPECT_EQ(tensorToVector<int32_t>(first.combo_tokens), (std::vector<int32_t>{2, 7, 4, 5, 8}));
                }
                if (type == SP_TYPE_DSPARK || role != RoleType::PREFILL) {
                    EXPECT_FALSE(result.propose_hidden_states.defined());
                }
                if (commit_only) {
                    EXPECT_FALSE(result.propose_token_ids.defined());
                    EXPECT_FALSE(result.propose_all_probs.defined());
                } else {
                    ASSERT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{2, count}));
                    EXPECT_TRUE(result.propose_token_ids.device().is_cpu());
                    if (type == SP_TYPE_DSPARK) {
                        EXPECT_FALSE(result.propose_all_probs.defined());
                        ASSERT_EQ(executor.dspark_q_.size(), 2u);
                        for (const auto id : {101, 202}) {
                            const auto& q = executor.dspark_q_.at(id);
                            EXPECT_EQ(q.sizes().vec(), (std::vector<int64_t>{count, params.model_config_.vocab_size}));
                            EXPECT_TRUE(q.is_cuda());
                            EXPECT_EQ(q.scalar_type(), torch::kFloat32);
                        }
                    } else if (role == RoleType::PREFILL) {
                        ASSERT_EQ(result.propose_all_probs.sizes().vec(), (std::vector<int64_t>{2, 1, 64}));
                        auto expected_q      = torch::zeros({2, 1, 64}, torch::kFloat32);
                        expected_q[0][0][10] = 1;
                        expected_q[1][0][11] = 1;
                        EXPECT_TRUE(torch::equal(result.propose_all_probs, expected_q));
                        ASSERT_EQ(result.propose_hidden_states.sizes().vec(), (std::vector<int64_t>{2, 4}));
                        auto expected_hidden = torch::arange(20, torch::kFloat32)
                                                   .reshape({5, 4})
                                                   .index_select(0, torch::tensor({1, 4}, torch::kLong));
                        EXPECT_TRUE(torch::equal(result.propose_hidden_states, expected_hidden));
                    } else {
                        EXPECT_FALSE(result.propose_all_probs.defined());
                    }
                    for (int row = 0; row < 2; ++row) {
                        for (int step = 0; step < count; ++step) {
                            EXPECT_EQ(result.propose_token_ids[row][step].item<int32_t>(),
                                      type == SP_TYPE_DSPARK ? 10 + row * width + step : 10 + row + 2 * step + offset);
                        }
                    }
                }
            }
        }
    }
}

TEST_F(PPExecutorTest, DSparkPublicationDrainsUpstreamPrefillButSkipsFusedAndWarmupWork) {
    for (const auto& config : std::vector<std::pair<int, bool>>{{1, false}, {2, false}, {2, true}}) {
        const auto stage  = config.first;
        const auto warmup = config.second;
        SCOPED_TRACE(::testing::Message() << "stage=" << stage << ", warmup=" << warmup);
        auto params                    = makeStageParams(stage, SP_TYPE_DSPARK);
        params.pd_sep_config.role_type = stage == 2 && !warmup ? RoleType::PDFUSION : RoleType::PREFILL;
        auto       propose             = makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, warmup, nullptr, nullptr, propose.get());
        auto*      wire               = attachTransport(executor);
        int        waits              = 0;
        const bool tracks_publication = !warmup && stage == 1;
        auto       target             = std::make_unique<RecordingStageModel>(params.parallelism_config);
        target->wait_publication = [&] {
            ++waits;
            return std::string();
        };
        executor.setModel(std::move(target));
        if (warmup) {
            auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
            stream->setIsFakeStream(true);
            ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
            executor.waitLastRun();
            EXPECT_TRUE(wire->sent_tensors.empty());
        } else {
            auto plan = makePlan(params);
            if (stage == 2) {
                auto draft              = installDSparkModels(executor, 3);
                draft->wait_publication = [&] {
                    ++waits;
                    return std::string();
                };
            }
            enqueuePlan(*wire, plan);
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            executor.waitLastRun();
            EXPECT_FALSE(wire->sent_tensors.empty());
            EXPECT_EQ(waits, tracks_publication ? 1 : 0);
            enqueuePlan(*wire, makeShutdownPlan());
            ASSERT_TRUE(executor.finish().ok());
        }
        EXPECT_EQ(waits, tracks_publication ? 2 : 0);
    }
}

TEST_F(PPExecutorTpTest, LastDSparkPrefillDrainsPublicationAfterResultAndBeforeNextForward) {
    ReplayTpBroadcast broadcasts;
    for (int rank : {0, 1}) {
        SCOPED_TRACE(rank);
        if (rank != 0) {
            broadcasts.replay();
        }
        auto params                    = makeTpStageParams(2, rank, SP_TYPE_DSPARK);
        params.pd_sep_config.role_type = RoleType::PREFILL;
        auto               propose = makeMtpProposeParams(params);
        ResultTaskGate     result_gate;
        std::promise<void> first_drain;
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto*      wire = attachTransport(executor);
        enqueuePlan(*wire, makePlan(params), rank != 0);
        size_t target_drained = 0;
        size_t draft_drained  = 0;
        auto   publication    = [&](size_t& drained, size_t forwards) {
            if (drained == forwards) {
                return std::string();
            }
            if (target_drained == 0 && draft_drained == 0) {
                first_drain.set_value();
            }
            {
                std::lock_guard<std::mutex> lock(executor.result_send_mutex_);
                EXPECT_FALSE(executor.result_send_task_.has_value());
            }
            EXPECT_EQ(forwards, drained + 1);
            drained = forwards;
            EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
            return std::string("local publication failed");
        };
        auto* target             = installModel<RecordingDraftModel>(executor);
        auto  draft              = installDSparkModels(executor, 3);
        target->wait_publication = [&] { return publication(target_drained, target->inputs.size()); };
        draft->wait_publication  = [&] { return publication(draft_drained, draft->inputs.size()); };
        if (rank == 0) {
            recordState(executor, 101)->on_update = [&] { result_gate.wait(); };
        }
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        EXPECT_EQ(target_drained, 0u);
        EXPECT_EQ(draft_drained, 0u);
        ASSERT_EQ(draft->inputs.size(), 1u);

        auto next_plan                  = makePlan(params);
        next_plan.finished_request_ids = {101, 202};
        enqueuePlan(*wire, next_plan, rank != 0);
        const auto expect_previous_publication_drained = [&] {
            EXPECT_EQ(target_drained, 1u);
            EXPECT_EQ(draft_drained, 1u);
        };
        target->on_forward = expect_previous_publication_drained;
        draft->on_forward  = expect_previous_publication_drained;
        if (rank == 0) {
            const bool result_pending = result_gate.waitUntilEntered();
            if (!result_pending) {
                result_gate.release();
            }
            ASSERT_TRUE(result_pending);

            std::promise<void> activation_received;
            auto               activation_ready = activation_received.get_future();
            auto               drain_started    = first_drain.get_future();
            wire->on_receive                    = [&](const torch::Tensor& tensor) {
                if (tensor.is_cuda()) {
                    activation_received.set_value();
                }
            };
            /** Hold the result to verify the next activation receive can proceed. */
            auto release_result = std::async(std::launch::async, [&] {
                const auto receive_status = activation_ready.wait_for(std::chrono::seconds(5));
                const auto drain_status   = drain_started.wait_for(std::chrono::milliseconds(200));
                result_gate.release();
                return std::make_pair(receive_status, drain_status);
            });
            const auto next_status                    = executor.process(ScheduleOutput{});
            const auto [receive_status, drain_status] = release_result.get();
            wire->on_receive                          = {};
            EXPECT_EQ(receive_status, std::future_status::ready);
            EXPECT_EQ(drain_status, std::future_status::timeout);
            EXPECT_FALSE(result_gate.timedOut());
            ASSERT_TRUE(next_status.ok());
        } else {
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        }
        ASSERT_EQ(draft->inputs.size(), 2u);

        enqueuePlan(*wire, makeShutdownPlan(), rank != 0);
        ASSERT_TRUE(executor.finish().ok());
        EXPECT_EQ(target_drained, 2u);
        EXPECT_EQ(draft_drained, 2u);
        if (rank == 0) {
            ASSERT_EQ(wire->sent_tensors.size(), 4u);
            const auto result = pp_serialization::deserializeExecutionResult(wire->sent_tensors[1]);
            ASSERT_EQ(result.request_errors.size(), 2u);
            for (const auto& error : result.request_errors) {
                EXPECT_TRUE(error.ok());
            }
        }
        EXPECT_EQ(broadcasts.position(), broadcasts.size());
    }
}

TEST_F(PPExecutorTest, PrefillHandoffUsesExplicitDraftOutputWithoutMtpBuffer) {
    auto params                    = makeStageParams(2, SP_TYPE_MTP, 1);
    params.pd_sep_config.role_type = RoleType::PREFILL;
    auto       propose             = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
    auto       draft         = std::make_unique<RecordingDraftModel>();
    draft->expose_mtp_hidden = false;
    executor.draft_model_    = std::move(draft);
    auto             plan    = makePlan(params);
    PPSamplingOutput sampling;
    sampling.sampler_output.token_ids = intTensor({7, 8}).reshape({2, 1});
    GptModelOutputs target_output;
    target_output.all_hidden_states = torch::full({5, 4}, -100.0f, torch::TensorOptions().device(torch::kCUDA));
    const auto result               = executor.runDraftStep(plan, target_output, sampling);
    auto       expected             = torch::arange(20, torch::kFloat32)
                        .reshape({5, 4})
                        .narrow(1, 0, 2)
                        .index_select(0, torch::tensor({1, 4}, torch::kLong));
    ASSERT_EQ(result.hidden_states.sizes().vec(), (std::vector<int64_t>{2, 2}));
    EXPECT_TRUE(torch::equal(result.hidden_states.cpu(), expected));
}

TEST_F(PPExecutorTest, LastDSparkHistoryDeltasMatchFullHistoryAcrossAcceptedPrefixesAndReordering) {
    constexpr int64_t width                           = 2;
    auto              params                          = makeStageParams(2, SP_TYPE_DSPARK, width);
    params.model_config_.attn_config.tokens_per_block = 4;
    auto            propose                           = makeMtpProposeParams(params);
    PPExecutor      delta(params, nullptr, false, nullptr, nullptr, propose.get());
    PPExecutor      full(params, nullptr, false, nullptr, nullptr, propose.get());
    auto*           delta_wire  = attachTransport(delta);
    auto*           full_wire   = attachTransport(full);
    auto*           delta_model = installModel<RecordingDraftModel>(delta);
    auto*           full_model  = installModel<RecordingDraftModel>(full);
    auto            delta_draft = installDSparkModels(delta, width);
    auto            full_draft  = installDSparkModels(full, width);
    ResourceContext resources;
    resources.cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(3, 32, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(resources.cache_manager->init());
    GenerateConfig config;
    config.max_new_tokens     = 20;
    config.do_sample          = true;
    config.top_k              = 0;
    config.temperature        = .8f;
    config.repetition_penalty = 1.7f;
    config.presence_penalty   = .4f;
    config.frequency_penalty  = .6f;
    config.random_seed        = 123;
    const RequestPrompts prompts{{101, {0, 1, 0, 1}}, {202, {2, 3, 2}}};
    RequestHistories     histories{{101, {prompts.at(101)}}, {202, {prompts.at(202)}}};
    auto                 first = makeStream(resources, params.model_config_, 101, prompts.at(101), config);
    config.random_seed         = 456;
    auto second                = makeStream(resources, params.model_config_, 202, prompts.at(202), config);
    for (const auto& stream : {first, second}) {
        stream->fakeInitKVBlock(12);
        auto buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
        buffer->propose_step = width;
        buffer->tokens       = torch::zeros({1, width + 1}, torch::kInt32);
        stream->setSPOutputBuffer(buffer);
    }
    PPBatchStreamProcessor                                                   producer(params.model_config_,
                                    params.pd_sep_config,
                                    ProfilingDebugLoggingConfig{},
                                    resources.cache_manager->cacheConfig(),
                                    params.sp_config,
                                    false);
    std::unordered_map<RequestId, int32_t>                                   cursors;
    std::unordered_map<RequestId, std::shared_ptr<RecordingLogitsProcessor>> delta_processors;
    std::unordered_map<RequestId, std::shared_ptr<RecordingLogitsProcessor>> full_processors;
    const std::vector<std::list<GenerateStreamPtr>>                          batches{
                                 {first, second}, {first, second}, {second, first}, {first, second}};
    const auto options = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
    for (size_t round = 0; round < batches.size(); ++round) {
        SCOPED_TRACE(round);
        const StreamGroups groups(batches[round]);
        TensorHolder       holder;
        auto               gathered = producer.gatherExecutionPlan(groups, {}, false, cursors, holder);
        ASSERT_TRUE(gathered.ok()) << gathered.status().ToString();
        const auto& plan      = gathered.value();
        const auto  ids       = tensorToVector<RequestId>(plan.sampling_plan.request_ids);
        auto        reference = fullHistoryPlan(plan, prompts, histories, full);
        if (round > 0) {
            EXPECT_LT(plan.sampling_plan.token_ids.numel(), reference.sampling_plan.token_ids.numel());
        }
        const int64_t score_width = round == 0 ? 1 : width + 1;
        auto          logits = torch::full({2 * score_width, 64}, -std::numeric_limits<float>::infinity(), options);
        auto          next_q_logits = torch::full({2 * width, 64}, -std::numeric_limits<float>::infinity(), options);
        std::vector<int32_t> accepted_lengths;
        const auto candidates = round == 0 ? torch::Tensor() : plan.model_input.combo_tokens.reshape({2, width + 1});
        for (size_t request = 0; request < ids.size(); ++request) {
            const auto id = ids[request];
            /** Point-mass Q fixes acceptance boundaries; correction/bonus rows still exercise seeded sampling
             * and history penalties. */
            const int reject_at = (round == 1 && id == 101) || (round == 3 && id == 202) ? 1 :
                                  round == 2 && id == 202                                ? 0 :
                                                                                           -1;
            accepted_lengths.push_back(round == 0 ? 1 : reject_at < 0 ? width + 1 : reject_at + 1);
            for (int64_t step = 0; step < score_width; ++step) {
                auto row = logits[request * score_width + step];
                if (round > 0 && step < width && (reject_at < 0 || step < reject_at)) {
                    row[candidates[request][step + 1].item<int32_t>()] = 0;
                } else {
                    row[histories.at(id).front().back()] = 1.5f;
                    row[32 + round]                      = .5f;
                }
            }
            for (int64_t step = 0; step < width; ++step) {
                const auto token                             = 10 + (id == 202 ? 4 : 0) + 2 * round + step;
                next_q_logits[request * width + step][token] = 0;
            }
        }
        delta_model->scripted_logits = logits;
        full_model->scripted_logits  = logits;
        delta_draft->scripted_logits = next_q_logits;
        full_draft->scripted_logits  = next_q_logits;
        enqueuePlan(*delta_wire, plan);
        enqueuePlan(*full_wire, reference);
        ASSERT_TRUE(delta.process(ScheduleOutput{}).ok());
        delta.waitLastRun();
        ASSERT_TRUE(full.process(ScheduleOutput{}).ok());
        full.waitLastRun();
        const auto actual   = lastResult(*delta_wire);
        const auto expected = lastResult(*full_wire);
        EXPECT_EQ(tensorToVector<int32_t>(actual.new_token_lengths), accepted_lengths);
        EXPECT_TRUE(torch::equal(actual.new_token_lengths, expected.new_token_lengths));
        EXPECT_TRUE(torch::equal(actual.propose_token_ids, expected.propose_token_ids));
        for (size_t request = 0; request < ids.size(); ++request) {
            const auto id = ids[request];
            ASSERT_TRUE(actual.request_errors[request].ok()) << actual.request_errors[request].ToString();
            ASSERT_TRUE(expected.request_errors[request].ok()) << expected.request_errors[request].ToString();
            const auto length = actual.new_token_lengths[request].item<int32_t>();
            EXPECT_TRUE(torch::equal(actual.new_token_ids[request].narrow(0, 0, length),
                                     expected.new_token_ids[request].narrow(0, 0, length)));
            EXPECT_EQ(delta.sampling_states_.at(id).token_history, histories.at(id));
            EXPECT_EQ(full.sampling_states_.at(id).token_history, histories.at(id));
            EXPECT_TRUE(torch::equal(delta.sampling_states_.at(id).sampling.generator.get_state(),
                                     full.sampling_states_.at(id).sampling.generator.get_state()));
            EXPECT_TRUE(torch::equal(delta.dspark_q_.at(id), full.dspark_q_.at(id)));
            if (round == 0) {
                auto       delta_processor = std::make_shared<RecordingLogitsProcessor>();
                auto       full_processor  = std::make_shared<RecordingLogitsProcessor>();
                const auto token           = actual.new_token_ids.narrow(0, request, 1);
                ASSERT_FALSE(delta_processor->updateStatus(token, 1).has_value());
                ASSERT_FALSE(full_processor->updateStatus(token, 1).has_value());
                delta.sampling_states_.at(id).sampling.logits_processors = {delta_processor};
                full.sampling_states_.at(id).sampling.logits_processors  = {full_processor};
                delta_processors.emplace(id, std::move(delta_processor));
                full_processors.emplace(id, std::move(full_processor));
            }
        }
        appendCommittedHistory(actual, histories);
        for (const auto id : ids) {
            const auto&                history = histories.at(id).front();
            const std::vector<int32_t> outputs(history.begin() + prompts.at(id).size(), history.end());
            EXPECT_EQ(tensorToVector<int32_t>(torch::cat(delta_processors.at(id)->committed_tokens, 1)), outputs);
            EXPECT_EQ(tensorToVector<int32_t>(torch::cat(full_processors.at(id)->committed_tokens, 1)), outputs);
        }
        dispatchSubmittedResult(producer, groups, actual);
        for (const auto& stream : groups.allStreams()) {
            EXPECT_EQ(stream->completeTokenIdsVec(0), histories.at(stream->streamId()).front());
        }
    }
}

TEST_F(PPExecutorTest, LastDSparkPrefillQIsConsumedByNextVerification) {
    constexpr int width            = 2;
    auto          params           = makeStageParams(2, SP_TYPE_DSPARK, width);
    params.pd_sep_config.role_type = RoleType::PDFUSION;
    auto       propose             = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
    auto*      wire                              = attachTransport(executor);
    auto*      target                            = installModel<RecordingDraftModel>(executor);
    target->next_tokens                          = {7, 8};
    auto                                   draft = installDSparkModels(executor, width);
    std::unordered_map<RequestId, int32_t> history_lengths;
    enqueuePlan(*wire, makePlan(params, false, false, history_lengths));
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    const auto prefill = lastResult(*wire);
    ASSERT_EQ(executor.dspark_q_.size(), 2u);
    EXPECT_FALSE(prefill.propose_all_probs.defined());

    auto verify                     = makePlan(params, true, false, history_lengths);
    verify.model_input.combo_tokens = torch::cat({prefill.new_token_ids, prefill.propose_token_ids}, 1).flatten();
    const auto expected             = torch::cat({prefill.propose_token_ids, intTensor({30, 31}).reshape({2, 1})}, 1);
    target->next_tokens             = tensorToVector<int32_t>(expected);
    draft->on_forward               = [&] { EXPECT_TRUE(executor.dspark_q_.empty()); };
    enqueuePlan(*wire, verify);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    const auto result = lastResult(*wire);
    EXPECT_TRUE(result.request_errors[0].ok());
    EXPECT_TRUE(result.request_errors[1].ok());
    EXPECT_TRUE(torch::equal(result.new_token_ids, expected));
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{width + 1, width + 1}));
    EXPECT_FALSE(result.propose_all_probs.defined());
    EXPECT_EQ(executor.dspark_q_.size(), 2u);
    EXPECT_TRUE(executor.dspark_q_.at(101).is_cuda());
}

TEST_F(PPExecutorTest, LastDSparkConsumesOldQBeforeDraftAndDiscardsQAfterUpdateFailure) {
    for (bool fake_cleanup : {false, true}) {
        SCOPED_TRACE(fake_cleanup);
        auto params                    = makeStageParams(2, SP_TYPE_DSPARK);
        params.pd_sep_config.role_type = RoleType::DECODE;
        auto       propose             = makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto*      wire = attachTransport(executor);
        auto       plan = makePlan(params, true);
        cacheDSparkProposals(executor, plan);
        auto failed = recordState(executor, 101);
        recordState(executor, 202);
        failed->update_error = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "state update failed after draft");
        const auto other_q   = executor.dspark_q_.at(202);
        executor.dspark_q_.emplace(303, other_q);
        auto* target        = installModel<RecordingDraftModel>(executor);
        target->next_tokens = {11, 12, 13, 14, 21, 22, 23, 24};
        auto draft          = installDSparkModels(executor, 3);
        draft->on_forward   = [&] {
            EXPECT_EQ(executor.dspark_q_.count(101), 0u);
            EXPECT_EQ(executor.dspark_q_.count(202), 0u);
            EXPECT_TRUE(torch::equal(executor.dspark_q_.at(303), other_q));
        };
        failed->on_update = [&] {
            EXPECT_EQ(draft->inputs.size(), 2u);
            EXPECT_TRUE(executor.dspark_q_.at(101).is_cuda());
            EXPECT_TRUE(executor.dspark_q_.at(202).is_cuda());
        };
        enqueuePlan(*wire, plan);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        const auto result = lastResult(*wire);
        EXPECT_EQ(result.request_errors[0].ToString(), failed->update_error->ToString());
        EXPECT_TRUE(result.request_errors[1].ok());
        EXPECT_FALSE(result.propose_all_probs.defined());
        EXPECT_EQ(executor.dspark_q_.count(101), 0u);
        EXPECT_EQ(executor.sampling_states_.count(101), 0u);
        EXPECT_EQ(executor.sampling_states_.count(202), 1u);
        EXPECT_TRUE(executor.dspark_q_.at(202).is_cuda());
        EXPECT_TRUE(torch::equal(executor.dspark_q_.at(303), other_q));

        /** Completion/cancellation can retire the new proposal without another verification. */
        draft->on_forward            = {};
        PPExecutionPlan cleanup      = fake_cleanup ? makeFakePlan(params, false) : PPExecutionPlan{};
        cleanup.model_input.skip_run = !fake_cleanup;
        cleanup.finished_request_ids = {101, 202, 303};
        enqueuePlan(*wire, cleanup);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        EXPECT_TRUE(executor.dspark_q_.empty());
        EXPECT_TRUE(executor.sampling_states_.empty());

        /** Reused IDs start with zero-padded handoffs; the old Q and failed processor must be gone. */
        plan.model_input.combo_tokens.reshape({2, executor.propose_step_ + 1}).slice(1, 1).zero_();
        enqueuePlan(*wire, plan);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        const auto reused = lastResult(*wire);
        EXPECT_TRUE(reused.request_errors[0].ok());
        EXPECT_TRUE(reused.request_errors[1].ok());
        EXPECT_EQ(executor.dspark_q_.size(), 2u);
    }
}

TEST_F(PPExecutorTest, LastDSparkMissingQRetiresFailedRequestState) {
    for (bool all_missing : {false, true}) {
        SCOPED_TRACE(all_missing);
        auto params                    = makeStageParams(2, SP_TYPE_DSPARK);
        params.pd_sep_config.role_type = RoleType::DECODE;
        auto       propose             = makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto*      wire = attachTransport(executor);
        auto       plan = makePlan(params, true);
        recordState(executor, 101);
        recordState(executor, 202);
        if (!all_missing) {
            cacheDSparkProposals(executor, plan);
            executor.dspark_q_.erase(202);
        }
        auto* target        = installModel<RecordingDraftModel>(executor);
        target->next_tokens = {11, 12, 13, 14, 21, 22, 23, 24};
        auto draft          = installDSparkModels(executor, 3);
        enqueuePlan(*wire, plan);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        const auto result = lastResult(*wire);
        EXPECT_EQ(result.request_errors[0].hasError(), all_missing);
        EXPECT_TRUE(result.request_errors[1].hasError());
        EXPECT_NE(result.request_errors[1].ToString().find("missing PP DSpARK proposal probabilities"),
                  std::string::npos);
        EXPECT_EQ(executor.dspark_q_.count(101), all_missing ? 0u : 1u);
        EXPECT_EQ(executor.dspark_q_.count(202), 0u);
        EXPECT_EQ(draft->inputs.size(), 2u);
        EXPECT_FALSE(result.propose_all_probs.defined());
    }
}

TEST_F(PPExecutorTest, LastDSparkHandoffVerifiesZeroCandidatesAndCachesNextQ) {
    constexpr int width            = 3;
    auto          params           = makeStageParams(2, SP_TYPE_DSPARK, width);
    params.pd_sep_config.role_type = RoleType::DECODE;
    auto       propose             = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
    auto*      wire = attachTransport(executor);

    auto plan                     = makePlan(params, true);
    plan.model_input.combo_tokens = intTensor({7, 0, 0, 0, 8, 0, 0, 0});
    plan.sampling_plan.do_sample.fill_(true);
    plan.sampling_plan.spec_do_sample.fill_(true);
    plan.sampling_plan.top_k.zero_();
    plan.sampling_plan.top_p.fill_(1);
    plan.model_input.input_lengths     = intTensor({4, 4});
    plan.model_input.prefix_lengths    = intTensor({2, 3});
    plan.model_input.sequence_lengths  = intTensor({});
    plan.model_input.lm_output_indexes = torch::arange(8, torch::kInt32);
    enqueuePlan(*wire, plan);

    auto                       target          = std::make_unique<RecordingDraftModel>();
    auto*                      recorded_target = target.get();
    auto                       target_logits   = torch::full({8, params.model_config_.vocab_size},
                                     -std::numeric_limits<float>::infinity(),
                                     torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    const std::vector<int32_t> target_tokens{40, 41, 42, 43, 50, 51, 52, 53};
    for (int64_t row = 0; row < target_logits.size(0); ++row) {
        target_logits[row][target_tokens[row]] = 100;
    }
    target->scripted_logits = target_logits;
    executor.setModel(std::move(target));
    auto  draft          = installDSparkModels(executor, width);
    auto* recorded_draft = draft.get();

    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());

    executor.waitLastRun();
    const auto result = lastResult(*wire);
    ASSERT_EQ(recorded_target->inputs.size(), 1u);
    EXPECT_TRUE(recorded_target->inputs[0].is_target_verify);
    ASSERT_EQ(result.new_token_ids.sizes().vec(), (std::vector<int64_t>{2, width + 1}));
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids.select(1, 0)), (std::vector<int32_t>{40, 50}));
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{1, 1}));
    ASSERT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{2, width}));
    EXPECT_FALSE(result.propose_all_probs.defined());
    ASSERT_EQ(executor.dspark_q_.size(), 2u);
    EXPECT_EQ(executor.dspark_q_.at(101).sizes().vec(), (std::vector<int64_t>{width, params.model_config_.vocab_size}));
    EXPECT_TRUE(executor.dspark_q_.at(101).is_cuda());
    ASSERT_EQ(recorded_draft->inputs.size(), 2u);
    EXPECT_TRUE(recorded_draft->inputs.front().is_target_verify);
    EXPECT_TRUE(recorded_draft->inputs.front().last_hidden_states.defined());
    EXPECT_TRUE(torch::equal(recorded_draft->inputs.front().combo_tokens, plan.model_input.combo_tokens));
    EXPECT_FALSE(recorded_draft->inputs.back().last_hidden_states.defined());
    EXPECT_EQ(tensorToVector<int32_t>(recorded_draft->inputs.back().prefix_lengths), (std::vector<int32_t>{3, 4}));
}

TEST_F(PPExecutorTest, LastDSparkMixedQVerifiesBeforeCommitAndFreshProposal) {
    constexpr int width            = 3;
    auto          params           = makeStageParams(2, SP_TYPE_DSPARK, width);
    params.pd_sep_config.role_type = RoleType::DECODE;
    auto       propose             = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
    auto*      wire                       = attachTransport(executor);
    auto       plan                       = makePlan(params, true);
    plan.model_input.combo_tokens         = intTensor({7, 11, 12, 13, 8, 0, 0, 0});
    plan.model_input.engram_token_windows = intTensor({7, 6, 5, 4, 11, 7, 6, 5, 12, 11, 7, 6, 13, 12, 11, 7,
                                                       8, 7, 6, 5, 0,  8, 7, 6, 0,  0,  8, 7, 0,  0,  0,  8})
                                                .reshape({8, 4});
    plan.sampling_plan.do_sample.fill_(true);
    plan.sampling_plan.spec_do_sample.fill_(true);
    plan.sampling_plan.top_k.zero_();
    plan.sampling_plan.top_p.fill_(1);
    plan.sampling_plan.temperature.fill_(1);
    plan.sampling_plan.random_seeds = {123, 456};
    recordState(executor, 101);
    const auto old_q = torch::zeros({width, params.model_config_.vocab_size},
                                    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    executor.dspark_q_.emplace(101, old_q);
    auto  target          = std::make_unique<RecordingDraftModel>();
    auto* recorded_target = target.get();
    auto  target_logits   = torch::full({2 * (width + 1), params.model_config_.vocab_size + 8},
                                     -std::numeric_limits<float>::infinity(),
                                     torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    /** Padding would dominate every real token if verify used the physical lm-head width. */
    target_logits.narrow(1, params.model_config_.vocab_size, 8).fill_(100);
    /** Q = P makes request 101 accept every candidate; request 202 rejects its zero-padded handoff. */
    for (int step = 0; step < width; ++step) {
        target_logits[step][11 + step] = 0;
        target_logits[step][40]        = 0;
        old_q[step][11 + step]         = .5;
        old_q[step][40]                = .5;
    }
    target_logits[width][43] = 0;
    for (int step = 0; step <= width; ++step) {
        target_logits[width + 1 + step][50 + step] = 0;
    }
    target->scripted_logits = target_logits;
    executor.setModel(std::move(target));
    auto       draft          = installDSparkModels(executor, width);
    auto*      recorded_draft = draft.get();
    const auto original_q     = old_q.clone();
    enqueuePlan(*wire, plan);

    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());

    executor.waitLastRun();
    const auto result = lastResult(*wire);
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{4, 1}));
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids[0]), (std::vector<int32_t>{11, 12, 13, 43}));
    EXPECT_EQ(result.new_token_ids[1][0].item<int32_t>(), 50);
    EXPECT_TRUE(torch::equal(old_q, original_q));
    ASSERT_EQ(recorded_target->inputs.size(), 1u);
    EXPECT_TRUE(recorded_target->inputs[0].is_target_verify);
    EXPECT_TRUE(torch::equal(recorded_target->inputs[0].engram_token_windows, plan.model_input.engram_token_windows));
    ASSERT_EQ(recorded_draft->inputs.size(), 2u);
    EXPECT_TRUE(recorded_draft->inputs[0].last_hidden_states.defined());
    EXPECT_TRUE(torch::equal(recorded_draft->inputs[0].combo_tokens, plan.model_input.combo_tokens));
    EXPECT_FALSE(recorded_draft->inputs[1].last_hidden_states.defined());
    EXPECT_FALSE(recorded_draft->inputs[0].engram_token_windows.defined());
    EXPECT_FALSE(recorded_draft->inputs[1].engram_token_windows.defined());
    EXPECT_EQ(tensorToVector<int32_t>(recorded_draft->inputs[1].prefix_lengths), (std::vector<int32_t>{6, 4}));
    EXPECT_FALSE(result.propose_all_probs.defined());
    const auto next_q = torch::stack({executor.dspark_q_.at(101), executor.dspark_q_.at(202)}).cpu();
    ASSERT_EQ(next_q.sizes().vec(), (std::vector<int64_t>{2, width, 64}));
    EXPECT_TRUE(torch::equal(next_q.sum(-1), torch::ones({2, width})));
    EXPECT_TRUE(torch::equal(next_q.argmax(-1).to(torch::kInt32), result.propose_token_ids));
    EXPECT_EQ(next_q[1].select(1, 0).sum().item<float>(), 0);
}

TEST_F(PPExecutorTest, LastDSparkProposalUsesRequestSamplingMode) {
    constexpr int width            = 2;
    auto          params           = makeStageParams(2, SP_TYPE_DSPARK, width);
    params.pd_sep_config.role_type = RoleType::DECODE;
    auto       propose             = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
    auto       draft  = installDSparkModels(executor, width);
    auto       logits = torch::full({2 * width, 64},
                              -std::numeric_limits<float>::infinity(),
                              torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    logits.select(1, 10).fill_(1);
    logits.select(1, 11).fill_(0);
    draft->scripted_logits = logits;
    const auto hidden      = torch::zeros({2 * (width + 1), 4}, logits.options());
    for (const auto& config :
         std::vector<std::pair<bool, bool>>{{false, false}, {false, true}, {true, false}, {true, true}}) {
        const bool do_sample = config.first;
        const bool non_top1  = config.second;
        SCOPED_TRACE(::testing::Message() << "do_sample=" << do_sample << ", non_top1=" << non_top1);
        GenerateConfig cfg;
        cfg.do_sample   = do_sample;
        cfg.top_k       = non_top1 ? 0 : 1;
        cfg.temperature = .5f;
        auto first      = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, cfg);
        auto second     = makeStream(ResourceContext{}, params.model_config_, 202, {3, 4, 5}, cfg);
        for (const auto& stream : {first, second}) {
            stream->update({intTensor({7}).reshape({1, 1}), 1}, false);
            auto proposals          = std::make_shared<SpeculativeExecutorStreamOutput>();
            proposals->propose_step = width;
            proposals->tokens       = intTensor({7, 11, 12}).reshape({1, width + 1});
            stream->setSPOutputBuffer(proposals);
        }
        TensorHolder                           holder;
        std::unordered_map<RequestId, int32_t> history_lengths;
        auto                                   gathered = executor.batch_stream_processor_->gatherExecutionPlan(
            StreamGroups({first, second}), {}, false, history_lengths, holder);
        ASSERT_TRUE(gathered.ok()) << gathered.status().ToString();
        auto&            plan = gathered.value();
        PPSamplingOutput sampling;
        sampling.verify_output.accept_tokens = intTensor({30, 31}).reshape({2, 1});
        sampling.verify_output.accept_len    = intTensor({1, 1});
        GptModelOutputs target_output;
        target_output.all_hidden_states  = hidden;
        const auto  result               = executor.runDraftStep(plan, target_output, sampling);
        const auto  q                    = torch::stack({executor.dspark_q_.at(101), executor.dspark_q_.at(202)});
        const float expected_temperature = do_sample && non_top1 ? .5f : 1.e-6f;
        const auto  expected_q = torch::softmax(logits / expected_temperature, -1).reshape({2, width, 64}).cpu();
        EXPECT_TRUE(q.is_cuda());
        EXPECT_TRUE(torch::equal(result.proposals.all_probs, q));
        EXPECT_TRUE(torch::allclose(q.cpu(), expected_q));
        if (!do_sample || !non_top1) {
            EXPECT_TRUE(torch::equal(result.proposals.token_ids.cpu(), torch::full({2, width}, 10, torch::kInt32)));
        }
    }
}

TEST_F(PPExecutorTest, LastVerifyKeepsAcceptanceForDraftWhileCappingStateUpdates) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (int width : {1, 3}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", K=" << width);
            auto params                    = makeStageParams(2, type, width);
            params.pd_sep_config.role_type = RoleType::DECODE;
            auto       propose             = makeMtpProposeParams(params);
            PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
            auto*      wire = attachTransport(executor);
            auto       plan = makePlan(params, true);
            cacheDSparkProposals(executor, plan);
            /** Verify the full proposal even when the remaining output budget permits fewer tokens. */
            const int remaining              = width == 1 ? 1 : 2;
            plan.sampling_plan.max_tokens[1] = plan.sampling_plan.sequence_lengths[1].item<int32_t>() + remaining;
            enqueuePlan(*wire, plan);
            auto  target          = std::make_unique<RecordingDraftModel>();
            auto* recorded_target = target.get();
            target->next_tokens   = width == 1 ? std::vector<int32_t>{40, 12, 21, 22} :
                                                 std::vector<int32_t>{40, 12, 13, 14, 21, 22, 23, 24};
            executor.setModel(std::move(target));
            auto*        draft_inputs = installDraftModel(executor, type, width);
            auto         first        = recordState(executor, 101);
            auto         second       = recordState(executor, 202);
            const size_t forwards     = type == SP_TYPE_DSPARK ? 2 : width;
            first->on_update          = [&] { EXPECT_EQ(draft_inputs->size(), forwards); };
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            executor.waitLastRun();
            const auto result = lastResult(*wire);
            EXPECT_EQ(result.sample_input_us, 0);
            EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{1, width + 1}));
            const auto accepted = torch::arange(21, 22 + width, torch::kInt32);
            EXPECT_TRUE(torch::equal(result.new_token_ids[1], accepted));
            ASSERT_EQ(first->committed_tokens.size(), 1u);
            ASSERT_EQ(second->committed_tokens.size(), 1u);
            EXPECT_EQ(tensorToVector<int32_t>(first->committed_tokens[0]), std::vector<int32_t>{40});
            EXPECT_TRUE(torch::equal(second->committed_tokens[0].flatten(), accepted.narrow(0, 0, remaining)));
            EXPECT_TRUE(result.request_errors[0].ok());
            EXPECT_TRUE(result.request_errors[1].ok());
            ASSERT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{2, width}));
            if (type == SP_TYPE_DSPARK) {
                EXPECT_FALSE(result.propose_all_probs.defined());
                ASSERT_EQ(executor.dspark_q_.size(), 2u);
                EXPECT_TRUE(executor.dspark_q_.at(101).is_cuda());
                EXPECT_EQ(executor.dspark_q_.at(101).sizes().vec(),
                          (std::vector<int64_t>{width, params.model_config_.vocab_size}));
            } else {
                EXPECT_FALSE(result.propose_all_probs.defined());
            }
            ASSERT_EQ(draft_inputs->size(), forwards);
            const auto& commit = draft_inputs->front();
            if (type == SP_TYPE_MTP) {
                EXPECT_TRUE(torch::equal(commit.combo_tokens.cpu(), torch::cat({intTensor({40}), accepted})));
                EXPECT_EQ(tensorToVector<int32_t>(commit.input_lengths), (std::vector<int32_t>{1, width + 1}));
                const auto rows = torch::cat({intTensor({0}), torch::arange(width + 1, 2 * (width + 1), torch::kInt32)})
                                      .to(torch::kCUDA, torch::kLong);
                EXPECT_TRUE(
                    torch::equal(commit.last_hidden_states, recorded_target->hidden_buffer.index_select(0, rows)));
                for (int step = 1; step < width; ++step) {
                    EXPECT_EQ(tensorToVector<int32_t>(draft_inputs->at(step).sequence_lengths),
                              (std::vector<int32_t>{2 + step, width + 3 + step}));
                }
            } else {
                EXPECT_TRUE(commit.last_hidden_states.defined());
                EXPECT_TRUE(torch::equal(commit.combo_tokens, plan.model_input.combo_tokens));
                const auto& next = draft_inputs->back();
                EXPECT_FALSE(next.last_hidden_states.defined());
                EXPECT_EQ(tensorToVector<int32_t>(next.prefix_lengths), (std::vector<int32_t>{3, width + 4}));
                auto expected  = torch::full({2, width}, 63, torch::kInt32);
                expected[0][0] = 40;
                expected[1][0] = 21 + width;
                EXPECT_TRUE(torch::equal(next.combo_tokens.cpu(), expected.flatten()));
            }
            if (type == SP_TYPE_DSPARK) {
                /** The head retires the length-limited row without another decode; an empty plan must release q. */
                PPExecutionPlan cleanup;
                cleanup.model_input.skip_run = true;
                cleanup.finished_request_ids = {202};
                enqueuePlan(*wire, cleanup);
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                executor.waitLastRun();
                EXPECT_EQ(executor.dspark_q_.count(202), 0u);
                EXPECT_EQ(executor.dspark_q_.count(101), 1u);
                cleanup.finished_request_ids = {101};
                enqueuePlan(*wire, cleanup);
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                executor.waitLastRun();
                EXPECT_TRUE(executor.dspark_q_.empty());
                EXPECT_EQ(draft_inputs->size(), forwards);
            }
        }
    }
}

TEST_F(PPExecutorTest, LastVerifyFailuresKeepDraftRowsForPartialAndWholeBatchErrors) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (bool initialization_failed : {false, true}) {
            for (bool all_failed : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "type=" << type << ", init_error=" << initialization_failed
                                                  << ", all_failed=" << all_failed);
                auto params                    = makeStageParams(2, type);
                params.pd_sep_config.role_type = RoleType::DECODE;
                auto       propose             = makeMtpProposeParams(params);
                PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                auto*      wire = attachTransport(executor);
                auto       plan = makePlan(params, true);
                cacheDSparkProposals(executor, plan);
                auto target         = std::make_unique<RecordingDraftModel>();
                target->next_tokens = {11, 40, 13, 14, 21, 22, 23, 24};
                executor.setModel(std::move(target));
                auto*      inputs = installDraftModel(executor, type, 3);
                const auto code =
                    initialization_failed ? ErrorCode::INVALID_PARAMS : ErrorCode::GRAMMAR_VERIFY_EXCEPTION;
                const ErrorInfo                           error(code, "verify failed");
                std::shared_ptr<RecordingLogitsProcessor> healthy;
                std::shared_ptr<RecordingLogitsProcessor> failed;
                if (initialization_failed) {
                    for (int row = all_failed ? 0 : 1; row < 2; ++row) {
                        plan.sampling_plan.logits_processor_configs[row].grammar_type  = "regex";
                        plan.sampling_plan.logits_processor_configs[row].grammar_value = "[ab]+";
                        if (type == SP_TYPE_DSPARK) {
                            const auto request_id = plan.sampling_plan.request_ids[row].item<int64_t>();
                            executor.dspark_q_.erase(request_id);
                            plan.model_input.combo_tokens.reshape({2, 4})[row].slice(0, 1).zero_();
                        }
                    }
                    if (!all_failed) {
                        healthy = recordState(executor, 101);
                    }
                } else {
                    healthy              = recordState(executor, 101);
                    failed               = recordState(executor, 202);
                    failed->verify_error = error;
                    if (all_failed) {
                        healthy->verify_error = error;
                    }
                }
                enqueuePlan(*wire, plan);
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                executor.waitLastRun();
                ASSERT_EQ(wire->sent_tensors.size(), 2u);
                const auto result = lastResult(*wire);
                EXPECT_EQ(result.request_errors[0].hasError(), all_failed);
                EXPECT_EQ(result.request_errors[1].code(), error.code());
                EXPECT_EQ(result.new_token_ids[1][0].item<int32_t>(), 21);
                if (!all_failed) {
                    EXPECT_EQ(result.new_token_lengths[0].item<int32_t>(), 2);
                }
                EXPECT_EQ(executor.sampling_states_.count(202), 0u);
                EXPECT_EQ(executor.sampling_states_.count(101), all_failed ? 0u : 1u);
                if (failed) {
                    EXPECT_TRUE(failed->committed_tokens.empty());
                }
                if (healthy) {
                    EXPECT_EQ(healthy->committed_tokens.size(), all_failed ? 0u : 1u);
                }
                EXPECT_EQ(inputs->size(), type == SP_TYPE_DSPARK ? 2u : 3u);
                EXPECT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{2, 3}));
                if (type == SP_TYPE_DSPARK) {
                    EXPECT_EQ(executor.dspark_q_.count(101), all_failed ? 0u : 1u);
                    EXPECT_EQ(executor.dspark_q_.count(202), 0u);
                }
            }
        }
    }
}

TEST_F(PPExecutorTest, LastOrdinaryFakeReturnsAResultButShutdownSkipsTargetAndDraft) {
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (bool decode : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", decode=" << decode);
            auto       params  = makeStageParams(2, type);
            auto       propose = makeMtpProposeParams(params);
            PPExecutor executor(
                params, nullptr, false, nullptr, nullptr, type == SP_TYPE_NONE ? nullptr : propose.get());
            auto* wire = attachTransport(executor);
            auto  plan = makeFakePlan(params, decode);
            enqueuePlan(*wire, plan);
            auto* recorded     = installModel<RecordingDraftModel>(executor);
            auto* draft_inputs = installDraftModel(executor, type, 3);
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            executor.waitLastRun();
            ASSERT_EQ(wire->sent_tensors.size(), 2u);
            EXPECT_TRUE(executor.sampling_states_.empty());
            EXPECT_TRUE(executor.dspark_q_.empty());
            const auto result = lastResult(*wire);
            EXPECT_EQ(result.sample_input_us, 0);
            const int token_count = draft_inputs && decode ? 4 : 1;
            EXPECT_EQ(result.new_token_ids.sizes().vec(), (std::vector<int64_t>{1, token_count}));
            EXPECT_EQ(result.new_token_lengths.item<int32_t>(), token_count);
            if (draft_inputs) {
                EXPECT_EQ(draft_inputs->size(), type == SP_TYPE_DSPARK ? 2u : 3u);
                EXPECT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{1, 3}));
            } else {
                EXPECT_FALSE(result.propose_token_ids.defined());
            }

            enqueuePlan(*wire, makeShutdownPlan());
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            executor.waitLastRun();
            EXPECT_TRUE(executor.stopped_);
            EXPECT_EQ(recorded->inputs.size(), 1u);
            EXPECT_EQ(wire->sent_tensors.size(), 2u);
            EXPECT_EQ(wire->receive_index.load(), wire->received_tensors.size());
            EXPECT_TRUE(executor.sampling_states_.empty());
            EXPECT_TRUE(executor.dspark_q_.empty());
            if (draft_inputs) {
                EXPECT_EQ(draft_inputs->size(), type == SP_TYPE_DSPARK ? 2u : 3u);
            }
            ASSERT_TRUE(executor.finish().ok());
            EXPECT_EQ(wire->sent_tensors.size(), 2u);
        }
    }
}

TEST_F(PPExecutorTest, LastVerifyIgnoresSamplerFailuresAfterTheRejectedPrefix) {
    auto       params  = makeStageParams(2, SP_TYPE_MTP);
    auto       propose = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
    auto*      wire = attachTransport(executor);
    auto       plan = makePlan(params, true);
    plan.sampling_plan.do_sample.fill_(true);
    plan.sampling_plan.top_k.fill_(2);
    plan.sampling_plan.spec_do_sample.fill_(false);
    enqueuePlan(*wire, plan);
    auto target = std::make_unique<RecordingDraftModel>();
    auto logits = torch::full(
        {8, 64}, -std::numeric_limits<float>::infinity(), torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    const std::vector<int> tokens{11, 12, 13, 14, 40, 22, 23, 24};
    for (int row = 0; row < 8; ++row) {
        logits[row][tokens[row]] = 100;
    }
    /** Row 4 already rejects the second request's proposal; row 7 is never committed. */
    logits[7].fill_(-std::numeric_limits<float>::infinity());
    target->scripted_logits = logits;
    executor.setModel(std::move(target));
    executor.draft_model_ = std::make_unique<RecordingDraftModel>();
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    const auto result = lastResult(*wire);
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{4, 1}));
    EXPECT_TRUE(result.request_errors[0].ok());
    EXPECT_TRUE(result.request_errors[1].ok());
    EXPECT_EQ(result.new_token_ids[1][0].item<int32_t>(), 40);
    EXPECT_TRUE(result.propose_token_ids.defined());
}

TEST_F(PPExecutorTest, LastDraftForwardUsesDraftCacheStrides) {
    for (bool multiple_groups : {false, true}) {
        SCOPED_TRACE(multiple_groups);
        auto       params       = makeStageParams(2, SP_TYPE_MTP, 1);
        auto       cache_config = test::makeSimpleMhaCacheConfig(1, 16, 4, DataType::TYPE_FP16);
        const auto draft_config = cache_config;
        if (multiple_groups) {
            cache_config.layer_num = 2;
            cache_config.fromGroupedSpecs(
                {test::makeMhaSpec("default", 4, TYPE_FP16, 1, 1), test::makeMhaSpec("extra", 4, TYPE_FP16, 1, 1)},
                {{0}, {1}},
                {CacheGroupType::FULL, CacheGroupType::FULL});
        }
        cache_config.mtp_sub_configs.push_back(cache_config.mergeMTPModule(draft_config, 0, cache_config.layer_num));
        cache_config.finalizeBlockNums(16, RuntimeConfig{});
        auto cache = std::make_shared<KVCacheManager>(cache_config);
        ASSERT_TRUE(cache->init());
        PPExecutor executor(params, cache, false);
        auto       draft                       = std::make_unique<RecordingDraftModel>();
        auto*      recorded                    = draft.get();
        executor.draft_model_                  = std::move(draft);
        executor.fast_topk_sampler_            = std::make_unique<speculative::FastTopKSampler>();
        auto plan                              = makePlan(params);
        plan.model_input.kv_block_stride_bytes = 17;
        plan.model_input.kv_scale_stride_bytes = 19;
        const auto       hidden = torch::zeros({5, 4}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
        PPSamplingOutput sampling;
        sampling.sampler_output.token_ids = intTensor({7, 8}).reshape({2, 1});
        GptModelOutputs target_output;
        target_output.all_hidden_states = hidden;
        executor.runDraftStep(plan, target_output, sampling);
        ASSERT_EQ(recorded->inputs.size(), 1u);
        const auto& expected = cache->getMTPModuleCacheConfig(0);
        ASSERT_EQ(expected.groupNums(), multiple_groups ? 2 : 1);
        if (multiple_groups) {
            /** Multiple cache groups require group-specific strides, including groups without local draft layers. */
            EXPECT_TRUE(expected.layerIdsForGroup("extra").empty());
            EXPECT_EQ(recorded->inputs[0].kv_block_stride_bytes, 0u);
            EXPECT_EQ(recorded->inputs[0].kv_scale_stride_bytes, 0u);
        } else {
            EXPECT_EQ(recorded->inputs[0].kv_block_stride_bytes, expected.group("default").kvBlockStrideBytes());
            EXPECT_EQ(recorded->inputs[0].kv_scale_stride_bytes, expected.group("default").kvScaleStrideBytes());
        }
        EXPECT_EQ(plan.model_input.kv_block_stride_bytes, 17);
        EXPECT_EQ(plan.model_input.kv_scale_stride_bytes, 19);
    }
}

TEST_F(PPExecutorTest, LastDraftChainUsesTargetAndPreviousDraftHidden) {
    for (bool expose_mtp_hidden : {false, true}) {
        SCOPED_TRACE(expose_mtp_hidden);
        auto       params = makeStageParams(2, SP_TYPE_MTP);
        PPExecutor executor(params, nullptr, false);
        auto       model            = std::make_unique<RecordingDraftModel>();
        auto*      recorded         = model.get();
        recorded->expose_mtp_hidden = expose_mtp_hidden;
        executor.draft_model_       = std::move(model);
        executor.fast_topk_sampler_ = std::make_unique<speculative::FastTopKSampler>();
        const int64_t hidden_width  = expose_mtp_hidden ? 4 : 2;
        const auto    target_hidden = torch::arange(20, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA))
                                       .reshape({5, 4})
                                       .narrow(1, 0, hidden_width);

        GptModelInputs target_input;
        target_input.combo_tokens          = intTensor({0, 1, 0, 3, 4});
        target_input.input_lengths         = intTensor({2, 3});
        target_input.prefix_lengths        = intTensor({3, 5});
        target_input.sequence_lengths      = intTensor({});
        target_input.lm_output_indexes     = intTensor({1, 4});
        target_input.request_id            = torch::tensor({101, 202}, torch::kInt64);
        target_input.request_pd_separation = torch::ones({2}, torch::kBool);
        target_input.cache_keys            = torch::ones({2, 3}, torch::kInt64);
        target_input.combo_position_ids    = intTensor({3, 4, 5, 6, 7});
        executor.position_id_len_factor_   = 1;

        PPExecutionPlan plan;
        plan.model_input                    = target_input;
        plan.sampling_plan.sequence_lengths = intTensor({5, 8});
        plan.draft_next_position_ids        = intTensor({5, 8});
        PPSamplingOutput sampling;
        sampling.sampler_output.token_ids = intTensor({1, 2, 4, 5}).reshape({2, 2}).cuda();
        GptModelOutputs target_output;
        target_output.all_hidden_states = target_hidden;
        const auto draft_output         = executor.runDraftStep(plan, target_output, sampling);
        EXPECT_TRUE(draft_output.proposals.token_ids.is_cuda());
        const auto proposed = draft_output.proposals.token_ids.cpu();
        ASSERT_EQ(recorded->inputs.size(), 3u);
        EXPECT_EQ(recorded->hidden_requests, (std::vector<int64_t>{5, 2, 2}));
        EXPECT_EQ(proposed.scalar_type(), torch::kInt32);
        EXPECT_TRUE(torch::equal(proposed, intTensor({10, 12, 14, 11, 13, 15}).reshape({2, 3})));
        EXPECT_TRUE(torch::equal(recorded->inputs.front().last_hidden_states, target_hidden));
        EXPECT_EQ(tensorToVector<int32_t>(recorded->inputs.front().combo_tokens),
                  (std::vector<int32_t>{1, 2, 3, 4, 5}));
        EXPECT_EQ(tensorToVector<int32_t>(recorded->inputs.front().combo_position_ids),
                  (std::vector<int32_t>{4, 5, 6, 7, 8}));
        for (int64_t step = 1; step < 3; ++step) {
            const auto& input = recorded->inputs[step];
            EXPECT_TRUE(torch::equal(input.combo_tokens.cpu(), proposed.select(1, step - 1)));
            EXPECT_TRUE(torch::equal(input.input_lengths.cpu(), intTensor({1, 1})));
            EXPECT_EQ(tensorToVector<int32_t>(input.combo_position_ids),
                      (std::vector<int32_t>{5 + static_cast<int32_t>(step), 8 + static_cast<int32_t>(step)}));
            EXPECT_FALSE(input.request_id.defined());
            EXPECT_FALSE(input.request_pd_separation.defined());
            EXPECT_FALSE(input.cache_keys.defined());
            auto expected_hidden = step == 1 ? torch::tensor({{4.f, 5.f, 6.f, 7.f}, {16.f, 17.f, 18.f, 19.f}}) :
                                               torch::arange(8, torch::kFloat32).reshape({2, 4}) + 100;
            EXPECT_TRUE(torch::equal(input.last_hidden_states.cpu(), expected_hidden.narrow(1, 0, hidden_width)));
        }
        EXPECT_TRUE(torch::equal(target_hidden.cpu(),
                                 torch::arange(20, torch::kFloat32).reshape({5, 4}).narrow(1, 0, hidden_width)));
    }
}

TEST_F(PPExecutorTpTest, LastDraftDecodeSynchronizesOnlyItsInitialInput) {
    for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE}) {
        for (const int64_t width : {1, 2, 3}) {
            for (const bool expose_mtp_hidden : {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << "type=" << type << ", width=" << width << ", mtp_hidden=" << expose_mtp_hidden);
                ReplayTpBroadcast   broadcasts;
                std::vector<size_t> root_forward_positions;
                for (const int rank : {0, 1}) {
                    SCOPED_TRACE(rank);
                    if (rank != 0) {
                        broadcasts.replay();
                    }
                    auto params                                               = makeTpStageParams(2, rank, type, width);
                    params.model_config_.attn_config.rope_config.index_factor = 2;
                    auto propose                                              = makeMtpProposeParams(params);
                    propose->mtp_model_params_->front()->gpt_weights.d2t_map =
                        63 - torch::arange(64, torch::TensorOptions(torch::kInt64).device(torch::kCUDA));
                    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                    ASSERT_NE(executor.fast_topk_sampler_, nullptr);

                    auto  model                 = std::make_unique<RecordingDraftModel>();
                    auto* recorded              = model.get();
                    recorded->expose_mtp_hidden = expose_mtp_hidden;
                    /** Rank-specific hidden values catch accidental rebroadcasts. */
                    recorded->hidden_offset = rank * 1000;
                    std::vector<size_t> forward_positions;
                    recorded->on_forward  = [&] { forward_positions.push_back(broadcasts.position()); };
                    executor.draft_model_ = std::move(model);

                    GptModelInputs input;
                    input.combo_tokens             = intTensor({0, 1, 0, 3, 4});
                    input.input_lengths            = intTensor({2, 3});
                    input.prefix_lengths           = intTensor({3, 5});
                    input.sequence_lengths         = intTensor({});
                    input.lm_output_indexes        = intTensor({1, 4});
                    input.combo_position_ids       = intTensor({3, 103, 4, 104, 5, 105, 6, 106, 7, 107});
                    input.kv_cache_block_id        = intTensor({1, 2, 3, 4, 5, 6}).reshape({2, 3});
                    input.kv_cache_kernel_block_id = input.kv_cache_block_id.clone();
                    const int64_t hidden_width     = expose_mtp_hidden ? 4 : 2;
                    auto target_hidden = torch::arange(20, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA))
                                             .reshape({5, 4})
                                             .narrow(1, 0, hidden_width);
                    PPExecutionPlan plan;
                    plan.model_input             = input;
                    plan.draft_next_position_ids = intTensor({5, 105, 8, 108});
                    PPSamplingOutput sampling;
                    if (rank == 0) {
                        plan.sampling_plan.sequence_lengths = intTensor({5, 8});
                        sampling.sampler_output.token_ids   = intTensor({2, 5}).reshape({2, 1});
                    }
                    GptModelOutputs target_output;
                    target_output.all_hidden_states = target_hidden;
                    const auto result               = executor.runDraftStep(plan, target_output, sampling);

                    ASSERT_EQ(recorded->inputs.size(), static_cast<size_t>(width));
                    ASSERT_EQ(forward_positions.size(), static_cast<size_t>(width));
                    EXPECT_GT(forward_positions.front(), 0u);
                    if (width > 1) {
                        EXPECT_GT(forward_positions[1], forward_positions[0]);
                    }
                    /** Only the prefill-to-decode transition broadcasts; later forwards reuse local state. */
                    for (int64_t step = 2; step < width; ++step) {
                        EXPECT_EQ(forward_positions[step], forward_positions[1]);
                    }
                    EXPECT_EQ(broadcasts.position(), forward_positions.back());
                    for (int64_t step = 1; step < width; ++step) {
                        const auto& decode = recorded->inputs[step];
                        const auto  offset = static_cast<int32_t>(step);
                        EXPECT_TRUE(
                            torch::equal(decode.combo_tokens.cpu(), intTensor({55 - 2 * offset, 54 - 2 * offset})));
                        EXPECT_TRUE(torch::equal(decode.input_lengths.cpu(), intTensor({1, 1})));
                        EXPECT_TRUE(torch::equal(decode.sequence_lengths.cpu(), intTensor({4 + offset, 7 + offset})));
                        EXPECT_TRUE(torch::equal(decode.combo_position_ids.cpu(),
                                                 intTensor({5 + offset, 105 + offset, 8 + offset, 108 + offset})));
                        EXPECT_TRUE(torch::equal(decode.kv_cache_block_id.cpu(), input.kv_cache_block_id));
                        EXPECT_TRUE(
                            torch::equal(decode.kv_cache_kernel_block_id.cpu(), input.kv_cache_kernel_block_id));
                        auto expected_hidden =
                            step == 1 ?
                                torch::tensor({{4.f, 5.f, 6.f, 7.f}, {16.f, 17.f, 18.f, 19.f}}) :
                                torch::arange(8, torch::kFloat32).reshape({2, 4}) + (step - 1) * 100 + rank * 1000;
                        EXPECT_TRUE(
                            torch::equal(decode.last_hidden_states.cpu(), expected_hidden.narrow(1, 0, hidden_width)));
                    }
                    if (rank == 0) {
                        root_forward_positions = forward_positions;
                        std::vector<int32_t> expected_tokens;
                        for (int row = 0; row < 2; ++row) {
                            for (int64_t step = 0; step < width; ++step) {
                                expected_tokens.push_back(static_cast<int32_t>(53 - 2 * step - row));
                            }
                        }
                        EXPECT_TRUE(torch::equal(result.proposals.token_ids.cpu(),
                                                 intTensor(std::move(expected_tokens)).reshape({2, width})));
                    } else {
                        EXPECT_EQ(forward_positions, root_forward_positions);
                        EXPECT_EQ(broadcasts.position(), broadcasts.size());
                        EXPECT_FALSE(result.proposals.token_ids.defined());
                        EXPECT_FALSE(result.proposals.all_probs.defined());
                    }
                    EXPECT_TRUE(executor.sampling_states_.empty());
                    EXPECT_TRUE(executor.dspark_q_.empty());
                }
            }
        }
    }
}

/** Last-stage TP/CP: replay draft broadcasts and retain lane inputs and rank-local CP features. */
TEST_F(PPExecutorTpTest, LastTpVerifySynchronizesAcceptedRowsAndKeepsPeersOutOfTargetSampling) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (bool all_failed : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", all_failed=" << all_failed);
            ReplayTpBroadcast           broadcasts;
            std::vector<GptModelInputs> root_inputs;
            torch::Tensor               root_hidden;
            std::vector<size_t>         root_forward_positions;
            for (int rank : {0, 1}) {
                SCOPED_TRACE(rank);
                if (rank != 0) {
                    broadcasts.replay();
                }
                auto params = makeTpStageParams(2, rank, type);
                if (type == SP_TYPE_MTP) {
                    params.model_config_.attn_config.rope_config.index_factor = 2;
                }
                auto propose = makeMtpProposeParams(params);
                if (type == SP_TYPE_DSPARK) {
                    propose->mtp_model_params_->front()->gpt_weights.dspark_markov_w2 =
                        torch::zeros({128, 1}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
                }
                PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                ASSERT_NE(executor.speculative_sampler_, nullptr);
                ASSERT_NE(executor.spec_logits_verify_runner_, nullptr);
                if (type == SP_TYPE_DSPARK) {
                    const auto& weights = propose->mtp_model_params_->front()->gpt_weights;
                    EXPECT_EQ(executor.dspark_markov_w1_.data_ptr(), weights.dspark_markov_w1.data_ptr());
                    EXPECT_EQ(executor.dspark_markov_w2_.data_ptr(), weights.dspark_markov_w2.data_ptr());
                    EXPECT_EQ(executor.dspark_markov_w2_.size(0), 64);
                }
                auto plan = makePlan(params, true);
                if (type == SP_TYPE_MTP) {
                    const auto positions                = intTensor({2, 3, 4, 5, 3, 4, 5, 6});
                    plan.model_input.combo_position_ids = torch::stack({positions, positions + 100}, -1).flatten();
                }
                auto* wire = attachTransport(executor);
                enqueuePlan(*wire, plan, rank != 0);
                std::vector<size_t> forward_positions;
                auto                target          = std::make_unique<RecordingCPTargetModel>(false, rank);
                auto*               recorded_target = target.get();
                target->next_tokens                 = {11, 40, 13, 14, 21, 22, 23, 24};
                target->on_forward                  = [&] {
                    EXPECT_EQ(broadcasts.position(), 0u);
                    forward_positions.push_back(broadcasts.position());
                };
                executor.setModel(std::move(target));
                auto* draft_inputs =
                    installDraftModel(executor, type, 3, [&] { forward_positions.push_back(broadcasts.position()); });
                if (rank == 0) {
                    cacheDSparkProposals(executor, plan);
                    auto healthy         = recordState(executor, 101);
                    auto failed          = recordState(executor, 202);
                    failed->verify_error = ErrorInfo(ErrorCode::GRAMMAR_VERIFY_EXCEPTION, "verify failed");
                    if (all_failed) {
                        healthy->verify_error = failed->verify_error;
                    }
                }
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                executor.waitLastRun();
                ASSERT_EQ(recorded_target->inputs.size(), 1u);
                EXPECT_TRUE(recorded_target->inputs[0].is_target_verify);
                EXPECT_FALSE(recorded_target->inputs[0].pp_intermediates.empty());
                const auto received_plan = pp_serialization::deserializePlan(wire->received_tensors[1]);
                EXPECT_EQ(received_plan.is_decode, rank == 0);
                EXPECT_TRUE(received_plan.model_input.is_target_verify);
                if (rank != 0) {
                    EXPECT_FALSE(received_plan.sampling_plan.request_ids.defined());
                    EXPECT_FALSE(received_plan.draft_next_position_ids.defined());
                }
                ASSERT_EQ(draft_inputs->size(), type == SP_TYPE_MTP ? 3u : 2u);
                ASSERT_EQ(forward_positions.size(), 1 + draft_inputs->size());
                if (type == SP_TYPE_MTP) {
                    EXPECT_GT(forward_positions[1], forward_positions[0]);
                    /** Draft decode stays local after accepted-row synchronization. */
                    EXPECT_EQ(forward_positions[3], forward_positions[2]);
                } else {
                    /** DSpARK commits the received verify input before synchronizing proposal inputs. */
                    EXPECT_EQ(forward_positions[1], forward_positions[0]);
                    EXPECT_GT(forward_positions[2], forward_positions[1]);
                }
                for (const auto& input : *draft_inputs) {
                    EXPECT_TRUE(input.pp_intermediates.empty());
                }
                /** TP peers select draft preparation from their received original target input. */
                EXPECT_EQ(draft_inputs->front().is_target_verify, type == SP_TYPE_DSPARK);
                if (rank == 0) {
                    root_hidden            = recorded_target->hidden_buffer.clone();
                    root_inputs            = *draft_inputs;
                    root_forward_positions = forward_positions;
                    ASSERT_EQ(wire->sent_tensors.size(), 2u);
                    EXPECT_EQ(tensorToVector<int32_t>(lastResult(*wire).new_token_lengths),
                              (std::vector<int32_t>{all_failed ? 1 : 2, 1}));
                } else {
                    EXPECT_TRUE(wire->sent_tensors.empty());
                    EXPECT_TRUE(executor.sampling_states_.empty());
                    EXPECT_TRUE(executor.dspark_q_.empty());
                    EXPECT_EQ(broadcasts.position(), broadcasts.size());
                    EXPECT_EQ(forward_positions, root_forward_positions);
                    for (size_t step = 0; step < draft_inputs->size(); ++step) {
                        EXPECT_TRUE(torch::equal(draft_inputs->at(step).combo_tokens.cpu(),
                                                 root_inputs[step].combo_tokens.cpu()));
                        EXPECT_TRUE(torch::equal(draft_inputs->at(step).input_lengths.cpu(),
                                                 root_inputs[step].input_lengths.cpu()));
                        EXPECT_TRUE(torch::equal(draft_inputs->at(step).prefix_lengths.cpu(),
                                                 root_inputs[step].prefix_lengths.cpu()));
                        EXPECT_TRUE(torch::equal(draft_inputs->at(step).sequence_lengths.cpu(),
                                                 root_inputs[step].sequence_lengths.cpu()));
                        if (type == SP_TYPE_MTP) {
                            EXPECT_TRUE(torch::equal(draft_inputs->at(step).combo_position_ids.cpu(),
                                                     root_inputs[step].combo_position_ids.cpu()));
                        }
                    }
                }
                if (type == SP_TYPE_MTP) {
                    const auto rows =
                        (all_failed ? intTensor({0, 4}) : intTensor({0, 1, 4})).to(torch::kCUDA, torch::kLong);
                    EXPECT_TRUE(
                        torch::equal(draft_inputs->front().last_hidden_states, root_hidden.index_select(0, rows)));
                    const auto expected_positions =
                        all_failed ? intTensor({2, 102, 3, 103}) : intTensor({2, 102, 3, 103, 3, 103});
                    EXPECT_TRUE(torch::equal(draft_inputs->front().combo_position_ids.cpu(), expected_positions));
                } else {
                    EXPECT_TRUE(torch::equal(draft_inputs->front().last_hidden_states, recorded_target->hidden_buffer));
                }
            }
        }
    }
}

TEST_F(PPExecutorTpTest, LastTpFixedVerifyKeepsAcceptedPositionsAcrossDraftSteps) {
    autil::EnvGuard layout("RTP_LLM_PP_DRAFT_INPUT_LAYOUT", "fixed");
    for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE}) {
        SCOPED_TRACE(type);
        ReplayTpBroadcast broadcasts;
        torch::Tensor     accepted_tokens;
        torch::Tensor     root_hidden;
        for (const int rank : {0, 1}) {
            SCOPED_TRACE(rank);
            if (rank != 0) {
                broadcasts.replay();
            }
            auto params                                               = makeTpStageParams(2, rank, type);
            params.pd_sep_config.role_type                            = RoleType::DECODE;
            params.model_config_.attn_config.rope_config.index_factor = 2;
            auto       propose                                        = makeMtpProposeParams(params);
            PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
            ASSERT_EQ(executor.draft_input_layout_, mtp::DraftInputLayout::FIXED_WIDTH);
            auto       plan                     = makePlan(params, true);
            const auto positions                = intTensor({2, 3, 4, 5, 3, 4, 5, 6});
            plan.model_input.combo_position_ids = torch::stack({positions, positions + 100}, -1).flatten();
            auto* wire = attachTransport(executor);
            enqueuePlan(*wire, plan, rank != 0);

            auto* target        = installModel<RecordingCPTargetModel>(executor, false, rank);
            target->next_tokens = {11, 40, 13, 14, 21, 22, 23, 24};
            std::vector<size_t> forward_positions;
            auto* draft_inputs =
                installDraftModel(executor, type, 3, [&] { forward_positions.push_back(broadcasts.position()); });
            ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
            executor.waitLastRun();

            if (rank == 0) {
                ASSERT_EQ(wire->sent_tensors.size(), 2u);
                const auto result = lastResult(*wire);
                ASSERT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{2, 4}));
                accepted_tokens = result.new_token_ids.flatten();
                root_hidden     = target->hidden_buffer;
            } else {
                EXPECT_TRUE(wire->sent_tensors.empty());
                EXPECT_TRUE(executor.sampling_states_.empty());
                EXPECT_EQ(broadcasts.position(), broadcasts.size());
            }

            ASSERT_EQ(draft_inputs->size(), 3u);
            ASSERT_EQ(forward_positions.size(), 3u);
            // FIXED_WIDTH sync packs combo_tokens, last_hidden_states, and lm_output_indexes into one broadcast.
            EXPECT_EQ(forward_positions[0], 1u);
            EXPECT_GT(forward_positions[1], forward_positions[0]);
            EXPECT_EQ(forward_positions[2], forward_positions[1]);
            const auto& prefill = draft_inputs->front();
            EXPECT_FALSE(prefill.is_target_verify);
            EXPECT_TRUE(prefill.combo_tokens.is_cuda());
            EXPECT_TRUE(torch::equal(prefill.combo_tokens.cpu(), accepted_tokens));
            EXPECT_TRUE(torch::equal(prefill.last_hidden_states, root_hidden));
            EXPECT_EQ(tensorToVector<int32_t>(prefill.input_lengths), (std::vector<int32_t>{4, 4}));
            EXPECT_EQ(tensorToVector<int32_t>(prefill.lm_output_indexes), (std::vector<int32_t>{1, 7}));
            for (int step = 1; step < 3; ++step) {
                SCOPED_TRACE(step);
                const auto& decode = draft_inputs->at(step);
                EXPECT_EQ(tensorToVector<int32_t>(decode.combo_tokens),
                          (std::vector<int32_t>{8 + 2 * step, 9 + 2 * step}));
                EXPECT_TRUE(decode.sequence_lengths.is_cuda());
                EXPECT_EQ(tensorToVector<int32_t>(decode.sequence_lengths), (std::vector<int32_t>{3 + step, 6 + step}));
                EXPECT_TRUE(decode.combo_position_ids.is_cuda());
                EXPECT_EQ(tensorToVector<int32_t>(decode.combo_position_ids),
                          (std::vector<int32_t>{3 + step, 103 + step, 6 + step, 106 + step}));
            }
        }
    }
}

TEST_F(PPExecutorTpTest, PrefillOnlyTpPeersFollowTheSameDraftScheduleAndKeepCpFeaturesLocal) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (bool cp : {false, true}) {
            for (int dp : {1, 2}) {
                SCOPED_TRACE(::testing::Message() << "type=" << type << ", cp=" << cp << ", dp=" << dp);
                ReplayTpBroadcast broadcasts;
                broadcasts.reduce_status = [](bool local_ok) {
                    ADD_FAILURE() << "prefill-only must not wait for PD publication";
                    return local_ok;
                };
                for (int rank : {0, 1}) {
                    SCOPED_TRACE(rank);
                    if (rank != 0) {
                        broadcasts.replay();
                    }
                    auto params                       = makeTpStageParams(2, rank, type);
                    params.parallelism_config.dp_size = dp;
                    params.parallelism_config.world_size *= dp;
                    params.parallelism_config.world_rank = 4 * dp + rank;
                    params.pd_sep_config.role_type       = cp ? RoleType::PREFILL : RoleType::PDFUSION;
                    if (cp) {
                        params.parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
                    }
                    auto propose = makeMtpProposeParams(params);
                    if (type == SP_TYPE_DSPARK && params.pd_sep_config.role_type == RoleType::PREFILL) {
                        /** Commit-only checkpoints omit proposal weights on every TP rank. */
                        propose->mtp_model_params_->front()->gpt_weights.dspark_markov_w1 = torch::Tensor();
                        propose->mtp_model_params_->front()->gpt_weights.dspark_markov_w2 = torch::Tensor();
                    }
                    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                    auto*      wire = attachTransport(executor);
                    const auto plan = makePlan(params, false, true);
                    enqueuePlan(*wire, plan, rank != 0);
                    auto* target = installModel<RecordingCPTargetModel>(executor, cp, rank);
                    auto* drafts = installDraftModel(executor, type, 3);
                    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                    executor.waitLastRun();
                    ASSERT_EQ(target->inputs.size(), 1u);
                    EXPECT_TRUE(target->inputs[0].skip_lm_head);
                    const size_t count = dp == 1 ? 0 : cp ? 1 : type == SP_TYPE_DSPARK ? 2 : 3;
                    ASSERT_EQ(drafts->size(), count);
                    for (const auto& input : *drafts) {
                        EXPECT_FALSE(input.skip_lm_head);
                        EXPECT_FALSE(input.pd_separation);
                    }
                    if (count != 0) {
                        const auto& first = drafts->front();
                        EXPECT_EQ(first.combo_tokens.numel(), 5);
                        EXPECT_TRUE(torch::equal(first.input_lengths.cpu(), plan.model_input.input_lengths));
                        const auto expected_hidden =
                            cp || type == SP_TYPE_DSPARK ?
                                target->hidden_buffer :
                                torch::arange(20, target->hidden_buffer.options()).reshape({5, 4});
                        EXPECT_TRUE(torch::equal(first.last_hidden_states, expected_hidden));
                        EXPECT_TRUE(first.pp_intermediates.empty());
                    }
                    EXPECT_TRUE(executor.sampling_states_.empty());
                    EXPECT_TRUE(executor.dspark_q_.empty());
                    if (rank == 0) {
                        EXPECT_EQ(lastResult(*wire).new_token_ids.sizes().vec(), (std::vector<int64_t>{2, 1}));
                    } else {
                        EXPECT_TRUE(wire->sent_tensors.empty());
                        EXPECT_EQ(broadcasts.position(), broadcasts.size());
                    }
                }
            }
        }
    }
}

TEST_F(PPExecutorTpTest, LastCpPrefillPreservesGlobalInputsAndRetainsRankLocalHidden) {
    for (auto type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (bool fake : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", fake=" << fake);
            ReplayTpBroadcast broadcasts;
            for (int rank : {0, 1}) {
                SCOPED_TRACE(rank);
                if (rank != 0) {
                    broadcasts.replay();
                }
                auto params                                        = makeTpStageParams(2, rank, type);
                params.pd_sep_config.role_type                     = RoleType::PREFILL;
                params.parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
                auto       propose                                 = makeMtpProposeParams(params);
                PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                const auto plan = fake ? makeFakePlan(params, false) : makePlan(params);
                auto*      wire = attachTransport(executor);
                enqueuePlan(*wire, plan, rank != 0);
                auto* recorded_target = installModel<RecordingCPTargetModel>(executor, true, rank);
                std::vector<GptModelInputs>* draft_inputs;
                RecordingDraftModel*         mtp_model = nullptr;
                if (type == SP_TYPE_DSPARK) {
                    auto draft   = installDSparkModels(executor, 3);
                    draft_inputs = &draft->inputs;
                } else {
                    auto draft            = std::make_unique<RecordingDraftModel>();
                    mtp_model             = draft.get();
                    draft_inputs          = &draft->inputs;
                    executor.draft_model_ = std::move(draft);
                }
                int reductions           = 0;
                broadcasts.reduce_status = [&](bool local_ok) {
                    ++reductions;
                    EXPECT_TRUE(local_ok);
                    return local_ok;
                };
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                executor.waitLastRun();
                EXPECT_EQ(reductions, 0);
                ASSERT_EQ(draft_inputs->size(), 1u);
                const auto& input = draft_inputs->front();
                ASSERT_EQ(recorded_target->inputs.size(), 1u);
                EXPECT_FALSE(recorded_target->inputs[0].pp_intermediates.empty());
                EXPECT_TRUE(input.pp_intermediates.empty());
                EXPECT_TRUE(torch::equal(input.input_lengths.cpu(), plan.model_input.input_lengths));
                EXPECT_EQ(input.combo_tokens.numel(), plan.model_input.combo_tokens.numel());
                if (type == SP_TYPE_DSPARK) {
                    EXPECT_TRUE(torch::equal(input.combo_tokens.cpu(), plan.model_input.combo_tokens));
                }
                EXPECT_TRUE(torch::equal(input.last_hidden_states, recorded_target->hidden_buffer));
                EXPECT_EQ(recorded_target->hidden_requests, std::vector<int64_t>{-1});
                EXPECT_EQ(tensorToVector<int32_t>(recorded_target->target_input_lengths),
                          fake ? std::vector<int32_t>{2} : (std::vector<int32_t>{2, 2}));
                EXPECT_EQ(input.last_hidden_states.size(0), fake ? 2 : 4);
                if (mtp_model) {
                    EXPECT_TRUE(mtp_model->hidden_requests.empty());
                    EXPECT_EQ(mtp_model->last_hidden_requests,
                              rank == 0 ? std::vector<int64_t>{fake ? 1 : 2} : std::vector<int64_t>{});
                } else {
                    EXPECT_TRUE(input.last_hidden_states.defined());
                }
                if (rank == 0) {
                    ASSERT_EQ(wire->sent_tensors.size(), 2u);
                    const auto result = lastResult(*wire);
                    if (type == SP_TYPE_MTP) {
                        EXPECT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{fake ? 1 : 2, 1}));
                        ASSERT_TRUE(result.propose_hidden_states.defined());
                        auto expected_hidden = mtp_model->hidden_buffer.index_select(
                            0, input.lm_output_indexes.to(mtp_model->hidden_buffer.device(), torch::kLong));
                        EXPECT_EQ(result.propose_hidden_states.size(1), 4);
                        EXPECT_TRUE(torch::equal(result.propose_hidden_states, expected_hidden.cpu()));
                    } else {
                        EXPECT_FALSE(result.propose_token_ids.defined());
                    }
                } else {
                    EXPECT_TRUE(wire->sent_tensors.empty());
                    EXPECT_EQ(broadcasts.position(), broadcasts.size());
                }
                EXPECT_EQ(executor.sampling_states_.empty(), fake || rank != 0);
            }
        }
    }
}

TEST_F(PPExecutorTest, LastChunkMatrixSamplesAndDraftsOnlyFinalRequests) {
    // Existing prefill tests cover all-final batches and draft widths. Focus on middle rows here.
    constexpr int width = 3;
    struct ChunkCase {
        SpeculativeType type;
        RoleType        role;
        int             dp;
        int             finals;
    };
    const ChunkCase cases[] = {
        {SP_TYPE_NONE, RoleType::PDFUSION, 1, 0},
        {SP_TYPE_NONE, RoleType::PDFUSION, 1, 1},
        {SP_TYPE_MTP, RoleType::PDFUSION, 1, 0},
        {SP_TYPE_MTP, RoleType::PDFUSION, 1, 1},
        {SP_TYPE_MTP, RoleType::PDFUSION, 2, 0},
        {SP_TYPE_MTP, RoleType::PREFILL, 1, 0},
        {SP_TYPE_MTP, RoleType::PREFILL, 1, 1},
        {SP_TYPE_EAGLE, RoleType::PDFUSION, 1, 1},
        {SP_TYPE_EAGLE, RoleType::PDFUSION, 2, 0},
        {SP_TYPE_DSPARK, RoleType::PDFUSION, 1, 0},
        {SP_TYPE_DSPARK, RoleType::PDFUSION, 1, 1},
        {SP_TYPE_DSPARK, RoleType::PDFUSION, 2, 0},
        {SP_TYPE_DSPARK, RoleType::PREFILL, 1, 1},
    };
    for (const auto& [type, role, dp, finals] : cases) {
        SCOPED_TRACE(testing::Message() << "type=" << type << " role=" << role << " dp=" << dp << " finals=" << finals);
        auto params                       = makeStageParams(2, type, width);
        params.pd_sep_config.role_type    = role;
        params.parallelism_config.dp_size = dp;
        params.parallelism_config.world_size *= dp;
        params.parallelism_config.world_rank *= dp;
        auto       propose = type == SP_TYPE_NONE ? nullptr : makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto*      wire                           = attachTransport(executor);
        auto       plan                           = makeChunkPlan(params, finals);
        plan.model_input.kv_cache_group_tags      = {"full"};
        plan.model_input.kv_cache_block_id        = intTensor({5, 6, 7, 8}).reshape({1, 2, 2});
        plan.model_input.kv_cache_kernel_block_id = plan.model_input.kv_cache_block_id.clone();
        if (finals == 0) {
            plan.model_input.prefix_lengths     = intTensor({4, 8});
            plan.model_input.combo_position_ids = intTensor({4, 5, 8, 9});
            plan.draft_next_position_ids        = intTensor({6, 10});
        }
        const auto original_tokens = plan.model_input.combo_tokens.clone();
        auto*      target          = installModel<RecordingDraftModel>(executor);
        target->next_tokens        = {7, 8};
        auto* drafts               = installDraftModel(executor, type, width);
        enqueuePlan(*wire, plan);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        const auto result = lastResult(*wire);
        EXPECT_EQ(result.request_ids.numel(), 2);
        EXPECT_EQ(result.request_outputs.size(), 2u);
        EXPECT_EQ(result.request_errors.size(), 2u);
        EXPECT_EQ(result.new_token_lengths.defined(), finals > 0);
        EXPECT_EQ(result.new_token_ids.defined(), finals > 0);
        if (finals > 0) {
            EXPECT_EQ(result.new_token_lengths.numel(), finals);
            EXPECT_EQ(result.new_token_ids.size(0), finals);
            EXPECT_EQ(result.new_token_lengths.sum().item<int>(), finals);
        }
        EXPECT_EQ(executor.sampling_states_.size(), static_cast<size_t>(finals));
        for (int row = finals; row < 2; ++row) {
            EXPECT_EQ(executor.sampling_states_.count(101 + row * 101), 0u);
            EXPECT_EQ(executor.dspark_q_.count(101 + row * 101), 0u);
        }
        ASSERT_EQ(target->inputs.size(), 1u);
        EXPECT_TRUE(torch::equal(target->inputs[0].combo_tokens.cpu(), original_tokens));
        if (type == SP_TYPE_NONE) {
            continue;
        }
        const bool   needs_chain = role == RoleType::PDFUSION && (finals > 0 || dp > 1);
        const size_t forwards    = !needs_chain ? 1 : type == SP_TYPE_DSPARK ? 2 : width;
        ASSERT_EQ(drafts->size(), forwards);
        EXPECT_EQ(drafts->front().input_lengths.numel(), 2);
        EXPECT_TRUE(
            torch::equal(drafts->front().kv_cache_kernel_block_id.cpu(), plan.model_input.kv_cache_kernel_block_id));
        const auto first_tokens = tensorToVector<int32_t>(drafts->front().combo_tokens);
        if (type != SP_TYPE_DSPARK) {
            EXPECT_EQ(first_tokens, (std::vector<int32_t>{2, finals > 0 ? 7 : 3, 12, 13}));
        } else {
            EXPECT_EQ(first_tokens, tensorToVector<int32_t>(original_tokens));
        }
        for (size_t step = 1; step < drafts->size(); ++step) {
            const auto& input = drafts->at(step);
            EXPECT_EQ(input.input_lengths.numel(), std::max(finals, 1));
            EXPECT_FALSE(input.is_fake_stream);
            EXPECT_TRUE(torch::equal(input.kv_cache_kernel_block_id.cpu(),
                                     plan.model_input.kv_cache_kernel_block_id.narrow(1, 0, std::max(finals, 1))));
            if (finals == 0) {
                EXPECT_FALSE(input.request_id.defined());
                if (type == SP_TYPE_MTP || type == SP_TYPE_EAGLE) {
                    EXPECT_EQ(input.combo_tokens.item<int32_t>(), 10 + 2 * (step - 1));
                    EXPECT_EQ(input.sequence_lengths.item<int32_t>(), 5 + step);
                    EXPECT_EQ(input.combo_position_ids.item<int32_t>(), 6 + step);
                    EXPECT_EQ(input.prefix_lengths.numel(), 0);
                } else {
                    EXPECT_EQ(input.prefix_lengths.item<int32_t>(), 6);
                    EXPECT_EQ(input.combo_tokens[0].item<int32_t>(), 0);
                }
            }
        }
        EXPECT_EQ(result.propose_token_ids.defined(),
                  finals > 0 && !(type == SP_TYPE_DSPARK && role == RoleType::PREFILL));
        if (result.propose_token_ids.defined()) {
            EXPECT_EQ(result.propose_token_ids.size(0), finals);
            if (type == SP_TYPE_MTP || type == SP_TYPE_EAGLE) {
                const auto expected = intTensor({10, 12, 14, 11, 13, 15}).reshape({2, 3});
                EXPECT_TRUE(
                    torch::equal(result.propose_token_ids,
                                 expected.narrow(0, 0, finals).narrow(1, 0, role == RoleType::PREFILL ? 1 : width)));
            }
        }
        if (role == RoleType::PREFILL && type != SP_TYPE_DSPARK && finals > 0) {
            EXPECT_EQ(result.propose_all_probs.size(0), finals);
            EXPECT_EQ(result.propose_hidden_states.size(0), finals);
        }
    }
}

TEST_F(PPExecutorTest, PrefillOnlyChunksKeepCompletionRowsAndDpDraftAlignment) {
    struct ChunkCase {
        SpeculativeType type;
        RoleType        role;
        int             dp;
        int             finals;
    };
    const ChunkCase cases[] = {
        {SP_TYPE_NONE, RoleType::PDFUSION, 1, 0},
        {SP_TYPE_NONE, RoleType::PDFUSION, 1, 1},
        {SP_TYPE_MTP, RoleType::PDFUSION, 1, 1},
        {SP_TYPE_MTP, RoleType::PDFUSION, 2, 0},
        {SP_TYPE_MTP, RoleType::PDFUSION, 2, 1},
        {SP_TYPE_MTP, RoleType::PREFILL, 2, 0},
        {SP_TYPE_MTP, RoleType::PREFILL, 2, 1},
        {SP_TYPE_DSPARK, RoleType::PDFUSION, 2, 0},
        {SP_TYPE_DSPARK, RoleType::PDFUSION, 2, 1},
        {SP_TYPE_DSPARK, RoleType::PREFILL, 2, 1},
    };
    for (const auto& [type, role, dp, finals] : cases) {
        SCOPED_TRACE(testing::Message() << "type=" << type << " role=" << role << " dp=" << dp << " finals=" << finals);
        auto params                       = makeStageParams(2, type);
        params.pd_sep_config.role_type    = role;
        params.parallelism_config.dp_size = dp;
        params.parallelism_config.world_size *= dp;
        params.parallelism_config.world_rank *= dp;
        auto       propose = type == SP_TYPE_NONE ? nullptr : makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto*      wire = attachTransport(executor);
        auto       plan = makeChunkPlan(params, finals, true);
        ASSERT_TRUE(plan.model_input.skip_lm_head);
        installModel<RecordingDraftModel>(executor);
        auto* drafts = installDraftModel(executor, type, 3);
        enqueuePlan(*wire, plan);
        ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
        executor.waitLastRun();
        auto result = lastResult(*wire);
        EXPECT_EQ(result.request_ids.numel(), 2);
        EXPECT_EQ(result.new_token_lengths.defined(), finals > 0);
        if (finals > 0) {
            EXPECT_EQ(result.new_token_lengths.numel(), finals);
            EXPECT_EQ(result.new_token_ids.size(0), finals);
            EXPECT_TRUE(result.new_token_lengths.eq(1).all().item<bool>());
        }
        EXPECT_TRUE(executor.sampling_states_.empty());
        if (type != SP_TYPE_NONE) {
            const size_t expected = dp == 1 ? 0 : role == RoleType::PREFILL ? 1 : type == SP_TYPE_DSPARK ? 2 : 3;
            ASSERT_EQ(drafts->size(), expected);
            for (const auto& input : *drafts) {
                EXPECT_FALSE(input.pd_separation);
            }
        }
    }
}

TEST_F(PPExecutorTest, FirstChunkSnapshotSurvivesLaterSubmissionsAndFeedsMetrics) {
    auto       params = makeStageParams(0);
    PPExecutor executor(params, nullptr, false);
    enableMetrics(executor);
    auto* wire = attachTransport(executor);
    installModel<RecordingStageModel>(executor, params.parallelism_config);
    auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2, 3, 4, 5, 6, 7}, 1);
    stream->setChunkSize(2);
    stream->setPPInflight();
    auto snapshot = PPBatchStreamProcessor::captureExecution(StreamGroups({stream}));
    EXPECT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    EXPECT_EQ(stream->reuseLength(), 2);
    stream->setChunkSize(4);
    stream->setPPInflight();
    EXPECT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    EXPECT_EQ(stream->reuseLength(), 6);
    EXPECT_EQ(stream->pp_inflight_.load(), 2u);
    {
        std::lock_guard<std::mutex> lock(executor.result_recv_mutex_);
        EXPECT_FALSE(executor.result_recv_tasks_.empty());
        if (!executor.result_recv_tasks_.empty()) {
            const auto& metrics = executor.result_recv_tasks_.back().executor_collector;
            EXPECT_EQ(metrics.max_seq_len, 7);
            EXPECT_EQ(metrics.max_seq_len_when_has_context, 7);
            EXPECT_EQ(metrics.execute_token_size, 4);
        }
    }
    auto ack = makeSingleTokenResult(stream->streamId(), 0);
    ack.new_token_lengths.zero_();
    StreamGroups::TokenCountsByPriority     counts;
    RtpLLMSpeculativeEngineMetricsCollector spec;
    executor.collectTokenCounts(snapshot, ack, counts, spec);
    EXPECT_EQ(counts[stream->priority()].context, 2);
    EXPECT_EQ(counts[stream->priority()].context_with_cache, 2);
    wire->enqueueObject(pp_serialization::serializeExecutionResult(ack));
    wire->enqueueObject(pp_serialization::serializeExecutionResult(ack));
    executor.drainPendingResults();
    EXPECT_EQ(stream->reuseLength(), 6);
    EXPECT_EQ(stream->seqLength(), 7);
    EXPECT_EQ(stream->pp_inflight_.load(), 0u);
    EXPECT_TRUE(stream->isContextStream());
}

TEST_F(PPExecutorTest, ChunkMetricsCountCachedTokensOnlyOnce) {
    auto       params = makeStageParams(0);
    PPExecutor executor(params, nullptr, false);
    enableMetrics(executor);
    for (const int reuse_length : {0, 2}) {
        SCOPED_TRACE(reuse_length);
        auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2, 3, 4, 5, 6}, 1);
        stream->setReuseLength(reuse_length);
        stream->setChunkSize(2);
        std::vector<PPExecutionSnapshot> snapshots;
        for (int chunk_start = reuse_length; chunk_start < 6; chunk_start += 2) {
            snapshots.push_back(PPBatchStreamProcessor::captureExecution(StreamGroups({stream})));
            stream->advanceChunk();
        }
        PPExecutionResult result;
        result.request_errors.resize(1);
        StreamGroups::TokenCountsByPriority     counts;
        RtpLLMSpeculativeEngineMetricsCollector speculative;
        for (const auto& snapshot : snapshots) {
            executor.collectTokenCounts(snapshot, result, counts, speculative);
        }
        ASSERT_EQ(counts.size(), 1u);
        const auto& token_counts = counts.at(stream->priority());
        EXPECT_EQ(token_counts.context, 6 - reuse_length);
        EXPECT_EQ(token_counts.context_with_cache, 6);
        EXPECT_EQ(token_counts.total, 6 - reuse_length);
        EXPECT_EQ(token_counts.generate, 0);
    }
}

TEST_F(PPExecutorTest, FinalChunkAdvancesBeforeItsRoundTripCompletes) {
    auto       params = makeStageParams(0);
    PPExecutor executor(params, nullptr, false);
    auto*      wire = attachTransport(executor);
    installModel<RecordingStageModel>(executor, params.parallelism_config);
    auto stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 1);
    stream->setChunkSize(4);
    stream->setPPInflight();

    ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    EXPECT_EQ(stream->reuseLength(), 2);
    EXPECT_EQ(stream->seqLength(), 2);
    EXPECT_TRUE(stream->isContextStream());
    EXPECT_EQ(stream->pp_inflight_.load(), 1u);

    wire->enqueueObject(pp_serialization::serializeExecutionResult(makeSingleTokenResult(101, 7)));
    executor.drainPendingResults();
    EXPECT_EQ(stream->reuseLength(), 2);
    EXPECT_EQ(stream->seqLength(), 3);
    EXPECT_FALSE(stream->isContextStream());
    EXPECT_EQ(stream->pp_inflight_.load(), 0u);
}

TEST_F(PPChunkLifecycleTest, CancelledOrExpiredMiddleChunksKeepKvUntilEveryReply) {
    for (const bool timeout : {false, true}) {
        SCOPED_TRACE(timeout);
        const auto free_blocks = resources_.cache_manager->freeBlocksNum();
        auto       stream      = makeQueuedStream(timeout ? 202 : 101, 24);
        ASSERT_TRUE(scheduler_->enqueue(stream).ok());
        for (int round = 0; round < 2; ++round) {
            auto schedule = scheduler_->schedule();
            ASSERT_TRUE(schedule.ok());
            ASSERT_EQ(schedule->streams, (std::list<GenerateStreamPtr>{stream}));
            ASSERT_TRUE(stream->isMiddleChunk());
            ASSERT_NO_FATAL_FAILURE(submit(*schedule));
        }
        ASSERT_EQ(stream->pp_inflight_.load(), 2u);
        ASSERT_EQ(stream->reuseLength(), 16);
        ASSERT_EQ(pending_results_.size(), 2u);
        const auto blocks = stream->curBlocksNum();
        ASSERT_GT(blocks, 0u);
        if (timeout) {
            stream->generateConfig()->timeout_ms = 1;
            stream->begin_time_us_ -= 10000000;
        } else {
            stream->reportError(ErrorCode::CANCELLED, "cancel with two middle chunks awaiting replies");
        }
        auto cancelled = scheduler_->schedule();
        ASSERT_TRUE(cancelled.ok());
        EXPECT_TRUE(cancelled->streams.empty());
        EXPECT_TRUE(cancelled->finished_request_ids.empty());
        EXPECT_EQ(stream->statusInfo().code(), timeout ? ErrorCode::GENERATE_TIMEOUT : ErrorCode::CANCELLED);
        EXPECT_EQ(stream->moveToNext(), StreamState::RUNNING);
        EXPECT_EQ(stream->curBlocksNum(), blocks);

        ASSERT_NO_FATAL_FAILURE(completeNext());
        EXPECT_EQ(stream->pp_inflight_.load(), 1u);
        auto partial = scheduler_->schedule();
        ASSERT_TRUE(partial.ok());
        EXPECT_TRUE(partial->streams.empty());
        EXPECT_TRUE(partial->finished_request_ids.empty());
        EXPECT_EQ(stream->curBlocksNum(), blocks);
        EXPECT_EQ(stream->reuseLength(), 16);
        EXPECT_EQ(stream->seqLength(), 24);
        EXPECT_FALSE(stream->hasOutput());

        ASSERT_NO_FATAL_FAILURE(completeNext());
        auto retired = scheduler_->schedule();
        ASSERT_TRUE(retired.ok());
        EXPECT_TRUE(retired->streams.empty());
        EXPECT_EQ(retired->finished_request_ids, (std::vector<int64_t>{stream->streamId()}));
        EXPECT_EQ(stream->pp_inflight_.load(), 0u);
        EXPECT_EQ(stream->curBlocksNum(), 0u);
        EXPECT_EQ(resources_.cache_manager->freeBlocksNum(), free_blocks);
        EXPECT_EQ(stream->seqLength(), 24);
        EXPECT_FALSE(stream->hasOutput());
        EXPECT_TRUE(scheduler_->empty());
        executor_->drainPendingResults();
    }
}

TEST_F(PPChunkLifecycleTest, CancelledPendingDecodeRetiresBeforeContextReplies) {
    const auto free_blocks = resources_.cache_manager->freeBlocksNum();
    auto       decode      = makeQueuedStream(101, 2);
    auto       context     = makeQueuedStream(202, 32);
    ASSERT_TRUE(scheduler_->enqueue(decode).ok());
    ASSERT_TRUE(scheduler_->enqueue(context).ok());
    auto first = scheduler_->schedule();
    ASSERT_TRUE(first.ok());
    ASSERT_EQ(first->streams, (std::list<GenerateStreamPtr>{decode, context}));
    EXPECT_FALSE(decode->isMiddleChunk());
    EXPECT_TRUE(context->isMiddleChunk());
    ASSERT_NO_FATAL_FAILURE(submit(*first));
    auto second = scheduler_->schedule();
    ASSERT_TRUE(second.ok());
    ASSERT_EQ(second->streams, (std::list<GenerateStreamPtr>{context}));
    ASSERT_NO_FATAL_FAILURE(submit(*second));
    ASSERT_EQ(context->pp_inflight_.load(), 2u);

    ASSERT_NO_FATAL_FAILURE(completeNext());
    EXPECT_FALSE(decode->isContextStream());
    EXPECT_FALSE(decode->isPPInflight());
    EXPECT_EQ(context->pp_inflight_.load(), 1u);
    auto parked = scheduler_->schedule();
    ASSERT_TRUE(parked.ok());
    ASSERT_EQ(parked->streams, (std::list<GenerateStreamPtr>{context}));
    ASSERT_NO_FATAL_FAILURE(submit(*parked));
    ASSERT_EQ(scheduler_->pending_decode_streams_, (std::list<GenerateStreamPtr>{decode}));
    ASSERT_GT(decode->curBlocksNum(), 0u);
    const auto decode_length  = decode->seqLength();
    const auto context_blocks = context->curBlocksNum();

    decode->reportError(ErrorCode::CANCELLED, "cancel while decode is parked behind context");
    auto cancelled = scheduler_->schedule();
    ASSERT_TRUE(cancelled.ok());
    EXPECT_EQ(cancelled->finished_request_ids, (std::vector<int64_t>{decode->streamId()}));
    ASSERT_EQ(cancelled->streams, (std::list<GenerateStreamPtr>{context}));
    ASSERT_NO_FATAL_FAILURE(submit(*cancelled));
    EXPECT_TRUE(scheduler_->pending_decode_streams_.empty());
    EXPECT_EQ(decode->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(decode->curBlocksNum(), 0u);
    EXPECT_EQ(decode->seqLength(), decode_length);
    EXPECT_EQ(context->pp_inflight_.load(), 3u);
    EXPECT_EQ(context->curBlocksNum(), context_blocks);
    EXPECT_TRUE(context->isContextStream());

    context->reportError(ErrorCode::CANCELLED, "finish the companion after checking parked decode retirement");
    for (int reply = 0; reply < 3; ++reply) {
        ASSERT_NO_FATAL_FAILURE(completeNext());
    }
    auto retired = scheduler_->schedule();
    ASSERT_TRUE(retired.ok());
    EXPECT_TRUE(retired->streams.empty());
    EXPECT_EQ(retired->finished_request_ids, (std::vector<int64_t>{context->streamId()}));
    EXPECT_EQ(context->curBlocksNum(), 0u);
    EXPECT_EQ(resources_.cache_manager->freeBlocksNum(), free_blocks);
    EXPECT_TRUE(scheduler_->empty());
    executor_->drainPendingResults();
}

TEST_F(PPExecutorTpTest, LastChunkTpPeersFollowRootCountsIncludingZeroFinals) {
    for (const auto type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (const int finals : {0, 1}) {
            for (const int dp : {1, 2}) {
                ReplayTpBroadcast           broadcasts;
                std::vector<GptModelInputs> root_inputs;
                for (const int rank : {0, 1}) {
                    SCOPED_TRACE(testing::Message() << "type=" << type << " finals=" << finals << " rank=" << rank);
                    if (rank != 0) {
                        broadcasts.replay();
                    }
                    auto params                       = makeTpStageParams(2, rank, type);
                    params.parallelism_config.dp_size = dp;
                    params.parallelism_config.world_size *= dp;
                    params.parallelism_config.world_rank = params.parallelism_config.pp_rank * 2 * dp + rank;
                    auto       propose                   = makeMtpProposeParams(params);
                    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                    auto*      wire = attachTransport(executor);
                    auto       plan = makeChunkPlan(params, finals);
                    enqueuePlan(*wire, plan, rank != 0);
                    installModel<RecordingDraftModel>(executor);
                    auto* drafts = installDraftModel(executor, type, 3);
                    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                    executor.waitLastRun();
                    ASSERT_EQ(drafts->size(), finals == 0 && dp == 1 ? 1u : type == SP_TYPE_DSPARK ? 2u : 3u);
                    if (type == SP_TYPE_MTP && finals == 0 && dp > 1) {
                        EXPECT_EQ(drafts->at(1).combo_tokens.item<int32_t>(), 10);
                        EXPECT_EQ(drafts->at(2).combo_tokens.item<int32_t>(), 12);
                    }
                    if (rank == 0) {
                        root_inputs = *drafts;
                    } else {
                        EXPECT_TRUE(executor.sampling_states_.empty());
                        EXPECT_TRUE(wire->sent_tensors.empty());
                        EXPECT_EQ(broadcasts.position(), broadcasts.size());
                        for (size_t step = 0; step < root_inputs.size(); ++step) {
                            EXPECT_TRUE(torch::equal(root_inputs[step].combo_tokens.cpu(),
                                                     drafts->at(step).combo_tokens.cpu()));
                            EXPECT_TRUE(torch::equal(root_inputs[step].input_lengths.cpu(),
                                                     drafts->at(step).input_lengths.cpu()));
                            EXPECT_EQ(drafts->at(step).is_middle_chunk_only, finals == 0);
                        }
                    }
                }
            }
        }
    }
}

TEST_F(PPExecutorTest, MiddleDSparkCompletionDoesNotWaitForPublication) {
    auto params                    = makeStageParams(2, SP_TYPE_DSPARK);
    params.pd_sep_config.role_type = RoleType::PREFILL;
    auto       propose             = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
    auto*      wire          = attachTransport(executor);
    auto       plan          = makeChunkPlan(params, 0);
    auto*      target        = installModel<RecordingDraftModel>(executor);
    int        waits         = 0;
    target->wait_publication = [&] {
        if (target->inputs.empty()) {
            return std::string();
        }
        ++waits;
        EXPECT_FALSE(wire->sent_tensors.empty());
        return std::string("test publication failure");
    };
    auto calls              = installDSparkModels(executor, 3);
    calls->wait_publication = [&] {
        if (calls->inputs.empty()) {
            return std::string();
        }
        ++waits;
        EXPECT_FALSE(wire->sent_tensors.empty());
        return std::string();
    };
    enqueuePlan(*wire, plan);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    executor.waitLastRun();
    EXPECT_EQ(waits, 0);
    EXPECT_EQ(calls->inputs.size(), 1u);
    const auto result = lastResult(*wire);
    EXPECT_FALSE(result.new_token_lengths.defined());
    ASSERT_EQ(result.request_errors.size(), 2u);
    for (const auto& error : result.request_errors) {
        EXPECT_TRUE(error.ok());
    }
    EXPECT_TRUE(executor.sampling_states_.empty());
    EXPECT_TRUE(executor.dspark_q_.empty());
    executor.drainCacheStorePublication();
    EXPECT_EQ(waits, 2);
}

TEST_F(PPExecutorTest, DSparkP2PPublicationDrainsBothWritersBeforeReturning) {
    auto params                    = makeStageParams(2, SP_TYPE_DSPARK);
    params.pd_sep_config.role_type = RoleType::PREFILL;
    auto       propose             = makeMtpProposeParams(params);
    auto       cache_config        = test::makeSimpleMhaCacheConfig(3, 16, 4, DataType::TYPE_FP16);
    const auto draft_config        = test::makeSimpleMhaCacheConfig(1, 16, 4, DataType::TYPE_FP16);
    cache_config.mtp_sub_configs.push_back(cache_config.mergeMTPModule(draft_config, 0, cache_config.layer_num));
    cache_config.finalizeBlockNums(16, RuntimeConfig{});
    auto cache = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(cache->init());
    ASSERT_EQ(cache->getMTPModuleCacheConfig(0).layer_num, 1u);
    PPExecutor executor(params, cache, false, nullptr, nullptr, propose.get());
    auto*      wire           = attachTransport(executor);
    auto*      target         = installModel<RecordingDraftModel>(executor);
    auto       draft          = installDSparkModels(executor, 3);
    bool       target_drained = false;
    bool       draft_drained  = false;
    target->wait_publication  = [&] {
        target_drained = !target->inputs.empty();
        return std::string();
    };
    draft->wait_publication = [&] {
        draft_drained = !draft->inputs.empty();
        return std::string();
    };
    auto plan = makePlan(params);
    ASSERT_TRUE(plan.model_input.pd_separation);
    ASSERT_FALSE(plan.model_input.skip_lm_head);
    enqueuePlan(*wire, plan);
    ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
    EXPECT_TRUE(target_drained);
    EXPECT_TRUE(draft_drained);
    executor.waitLastRun();
}

TEST_F(PPExecutorTpTest, LastCpChunkKeepsLocalFeaturesAndNarrowsOnlyTheHandoffRows) {
    for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (const int finals : {0, 1}) {
            ReplayTpBroadcast broadcasts;
            for (const int rank : {0, 1}) {
                SCOPED_TRACE(testing::Message() << "type=" << type << " finals=" << finals << " rank=" << rank);
                if (rank != 0) {
                    broadcasts.replay();
                }
                auto params                                        = makeTpStageParams(2, rank, type);
                params.pd_sep_config.role_type                     = RoleType::PREFILL;
                params.parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
                auto       propose                                 = makeMtpProposeParams(params);
                PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
                auto*      wire          = attachTransport(executor);
                auto       plan          = makeChunkPlan(params, finals);
                auto*      target        = installModel<RecordingCPTargetModel>(executor, true, rank);
                auto*      drafts        = installDraftModel(executor, type, 3);
                int        reductions    = 0;
                broadcasts.reduce_status = [&](bool local_ok) {
                    ++reductions;
                    EXPECT_TRUE(local_ok);
                    return local_ok;
                };
                enqueuePlan(*wire, plan, rank != 0);
                ASSERT_TRUE(executor.process(ScheduleOutput{}).ok());
                executor.waitLastRun();
                EXPECT_EQ(reductions, 0);
                ASSERT_EQ(drafts->size(), 1u);
                EXPECT_TRUE(torch::equal(drafts->front().last_hidden_states, target->hidden_buffer));
                EXPECT_TRUE(torch::equal(drafts->front().input_lengths.cpu(), plan.model_input.input_lengths));
                if (rank == 0) {
                    const auto result = lastResult(*wire);
                    EXPECT_EQ(result.new_token_lengths.defined(), finals > 0);
                    if (finals > 0) {
                        EXPECT_EQ(result.new_token_lengths.numel(), finals);
                        EXPECT_EQ(result.new_token_lengths.sum().item<int>(), finals);
                    }
                    if (type != SP_TYPE_DSPARK && finals > 0) {
                        ASSERT_TRUE(result.propose_hidden_states.defined());
                        auto* draft = static_cast<RecordingDraftModel*>(executor.draft_model_.get());
                        EXPECT_EQ(draft->last_hidden_requests, (std::vector<int64_t>{2}));
                        EXPECT_TRUE(draft->hidden_requests.empty());
                        const auto indexes = drafts->front()
                                                 .lm_output_indexes.narrow(0, 0, finals)
                                                 .to(draft->hidden_buffer.device(), torch::kLong);
                        EXPECT_TRUE(torch::equal(result.propose_hidden_states,
                                                 draft->hidden_buffer.index_select(0, indexes).cpu()));
                    } else {
                        EXPECT_FALSE(result.propose_hidden_states.defined());
                    }
                } else {
                    EXPECT_TRUE(wire->sent_tensors.empty());
                    EXPECT_EQ(broadcasts.position(), broadcasts.size());
                }
            }
        }
    }
}

TEST_F(PPExecutorTest, ChunkDraftPreparationDoesNotMutateTheTargetSnapshot) {
    for (const int finals : {0, 1}) {
        SCOPED_TRACE(finals);
        auto       params  = makeStageParams(2, SP_TYPE_MTP);
        auto       propose = makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, false, nullptr, nullptr, propose.get());
        auto       plan                     = makeChunkPlan(params, finals);
        plan.model_input.combo_position_ids = intTensor({0, 1, 0, 1}).pin_memory();
        plan.draft_next_position_ids        = intTensor({2, 2});
        const auto       tokens             = plan.model_input.combo_tokens.clone();
        const auto       positions          = plan.model_input.combo_position_ids.clone();
        PPSamplingOutput sampling;
        if (finals > 0) {
            sampling.sampler_output.token_ids = intTensor({99, 7}).reshape({1, 2}).cuda();
        }
        auto*           drafts = installDraftModel(executor, SP_TYPE_MTP, 3);
        GptModelOutputs target_output;
        target_output.all_hidden_states = torch::ones({4, 4}, torch::TensorOptions().device(torch::kCUDA));
        const auto output               = executor.runDraftStep(plan, target_output, sampling);
        EXPECT_TRUE(torch::equal(plan.model_input.combo_tokens, tokens));
        EXPECT_TRUE(torch::equal(plan.model_input.combo_position_ids, positions));
        ASSERT_EQ(drafts->size(), finals > 0 ? 3u : 1u);
        EXPECT_EQ(tensorToVector<int32_t>(drafts->front().combo_tokens),
                  (std::vector<int32_t>{2, finals > 0 ? 7 : 3, 12, 13}));
        EXPECT_EQ(tensorToVector<int32_t>(drafts->front().combo_position_ids), (std::vector<int32_t>{1, 2, 1, 2}));
        EXPECT_TRUE(drafts->front().combo_position_ids.is_pinned());
        if (finals > 0) {
            EXPECT_EQ(drafts->at(1).input_lengths.numel(), 1);
            EXPECT_EQ(output.proposals.token_ids.size(0), 1);
        } else {
            EXPECT_FALSE(output.proposals.token_ids.defined());
        }
    }
}

TEST_F(PPExecutorTest, MiddleOnlyBlockDraftWithOwnedSamplingHandlesEmptySamplingPlan) {
    auto       params                    = makeStageParams(2, SP_TYPE_DSPARK);
    params.parallelism_config.dp_size    = 2;
    params.parallelism_config.world_size *= 2;
    params.parallelism_config.world_rank *= 2;
    auto       propose                   = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, propose.get());
    executor.draft_caps_.owns_draft_sampling = true;
    executor.draft_caps_.sample_method.clear();

    auto  plan   = makeChunkPlan(params, /*finals=*/0);
    auto* drafts = installDraftModel(executor, SP_TYPE_DSPARK, 3);

    GptModelOutputs target_output;
    target_output.all_hidden_states = torch::ones({4, 4}, torch::TensorOptions().device(torch::kCUDA));
    const auto output               = executor.runDraftStep(plan, target_output, PPSamplingOutput{});
    EXPECT_FALSE(output.proposals.token_ids.defined());
    ASSERT_EQ(drafts->size(), 2u);
    ASSERT_TRUE(drafts->at(1).draft_sampling_inputs.defined());
    EXPECT_EQ(drafts->at(1).draft_sampling_inputs.temperatures.numel(), 1);
    EXPECT_EQ(drafts->at(1).draft_sampling_inputs.top_k.numel(), 1);
    EXPECT_EQ(drafts->at(1).draft_sampling_inputs.top_p.numel(), 1);
    EXPECT_EQ(drafts->at(1).draft_sampling_inputs.anchors.numel(), 1);
}

TEST_F(PPExecutorTpTest, LastStageInitializesDraftResourcesAndClonesCommitWrapper) {
    auto main_mod = py::module_::import("__main__");
    if (!py::hasattr(main_mod, "PyModelInitResources")) {
        py::class_<torch_ext::PyModelInitResources>(main_mod, "PyModelInitResources");
    }
    if (!py::hasattr(main_mod, "PyDraftInitResources")) {
        py::class_<torch_ext::PyDraftInitResources>(main_mod, "PyDraftInitResources")
            .def_readonly("max_target_n_blocks", &torch_ext::PyDraftInitResources::max_target_n_blocks)
            .def_readonly("shared_target_kv_aliased", &torch_ext::PyDraftInitResources::shared_target_kv_aliased)
            .def_readonly("is_commit_wrapper", &torch_ext::PyDraftInitResources::is_commit_wrapper);
    }
    py::dict scope;
    py::exec(R"(
class FakePythonStageModel:
    def __init__(self, tag="base"):
        self.tag = tag
        self.init_resource_calls = []
        self.initialize_called = False
        self.clones = []

    def get_speculative_capabilities(self):
        return {
            "propose_method": "forward_propose",
            "commit_method": "forward_commit",
            "supports_cuda_graph_clone": True,
            "skip_post_layers_on_commit": False,
            "needs_target_verify_seq_len_plus_1": False,
        }

    def forward(self, inputs, fmha_impl=None):
        return None

    def forward_propose(self, inputs, fmha_impl=None):
        return None

    def forward_commit(self, inputs, fmha_impl=None):
        return None

    def get_draft_input_policy(self):
        return {
            "multimodal_shift_mode": "none",
            "has_prepare_draft_prefill_hook": True,
        }

    def prepare_draft_prefill_inputs(self, inputs, ctx):
        return inputs

    def initialize_draft_resources(self, resources):
        self.init_resource_calls.append(
            (self.tag, resources.max_target_n_blocks, resources.shared_target_kv_aliased, resources.is_commit_wrapper)
        )

    def clone_for_cuda_graph(self):
        cloned = type(self)(tag="commit_clone")
        self.clones.append(cloned)
        return cloned

    def run_post_layers(self, *args, **kwargs):
        return None

    def initialize(self, _resources):
        self.initialize_called = True
        return True

target_model = FakePythonStageModel(tag="target")
draft_model = FakePythonStageModel(tag="draft")
)",
             py::globals(),
             scope);

    auto params        = makeStageParams(2, SP_TYPE_DSPARK);
    params.py_model    = scope["target_model"];
    params.py_sp_model = scope["draft_model"];
    auto       propose = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, propose.get());

    py::list base_calls = scope["draft_model"].attr("init_resource_calls");
    ASSERT_EQ(py::len(base_calls), 1u);
    auto base_tuple = base_calls[0].cast<py::tuple>();
    EXPECT_EQ(base_tuple[0].cast<std::string>(), "draft");
    EXPECT_FALSE(base_tuple[3].cast<bool>());

    py::list clones = scope["draft_model"].attr("clones");
    ASSERT_EQ(py::len(clones), 1u);
    py::list clone_calls = clones[0].attr("init_resource_calls");
    ASSERT_EQ(py::len(clone_calls), 1u);
    auto clone_tuple = clone_calls[0].cast<py::tuple>();
    EXPECT_EQ(clone_tuple[0].cast<std::string>(), "commit_clone");
    EXPECT_TRUE(clone_tuple[3].cast<bool>());

    ASSERT_NE(executor.draft_model_, nullptr);
    ASSERT_NE(executor.draft_commit_model_, nullptr);
    EXPECT_EQ(executor.batch_stream_processor_->draft_input_policy_.multimodal_shift_mode,
              mtp::MultimodalShiftMode::NONE);
    EXPECT_TRUE(executor.batch_stream_processor_->draft_input_policy_.has_prepare_draft_prefill_hook);
}

TEST_F(PPExecutorTpTest, FirstStageSyncsDraftInputPolicyAndGatherExecutionPlanHonorsMode) {
    py::dict scope;
    py::exec(R"(
class Stage0PolicyModel:
    def __init__(self, mode, has_hook=False):
        self.mode = mode
        self.has_hook = has_hook

    def get_draft_input_policy(self):
        return {
            "multimodal_shift_mode": self.mode,
            "has_prepare_draft_prefill_hook": self.has_hook,
        }

    def prepare_draft_prefill_inputs(self, inputs, ctx):
        return inputs

none_model = Stage0PolicyModel("none", has_hook=False)
hook_model = Stage0PolicyModel("python_hook", has_hook=True)
)",
             py::globals(),
             scope);

    auto make_pp2_stage0_params = []() {
        auto params                                        = makeMtpParams(1);
        params.model_config_.num_layers                    = 2;
        params.model_config_.mm_model_config.is_multimodal = true;
        params.parallelism_config.pp_size                  = 2;
        params.parallelism_config.world_size               = 2;
        params.parallelism_config.pp_stage_layer_counts    = {1, 1};
        params.parallelism_config.pp_rank                  = 0;
        params.parallelism_config.world_rank               = 0;
        params.sp_config.type                              = SP_TYPE_MTP;
        params.sp_config.gen_num_per_cycle                 = 1;
        return params;
    };

    auto make_middle_mm_stream = [](const ModelConfig& model_config) {
        auto input                             = std::make_shared<GenerateInput>();
        input->request_id                      = 9001;
        input->input_ids                       = intTensor({10, 11, -1, -1, -1, -1, 12, 13});
        input->generate_config                 = std::make_shared<GenerateConfig>();
        input->generate_config->max_new_tokens = 4;
        input->mm_locs                         = torch::tensor({2}, torch::kInt32);
        input->text_tokens_mask                = intTensor({1, 1, 0, 0, 0, 0, 1, 1});
        input->multimodal_features             = std::vector<torch::Tensor>{torch::ones({4, 4}, torch::kFloat32)};
        RuntimeConfig rt;
        rt.fifo_scheduler_config.prefill_chunk_size = 0;
        auto stream =
            std::make_shared<NormalGenerateStream>(input, model_config, rt, ResourceContext{}, nullptr);
        EXPECT_FALSE(stream->hasError()) << stream->statusInfo().ToString();
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setNeedReleaseResource(false);
        stream->setChunkSize(4);
        EXPECT_TRUE(stream->isMiddleChunk());
        return stream;
    };

    // Case 1: Stage 0 with py_sp_model declaring NONE omits draft_shifted_multimodal.
    {
        auto params        = make_pp2_stage0_params();
        params.py_sp_model = scope["none_model"];
        auto       propose = makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, propose.get());
        EXPECT_EQ(executor.draft_model_, nullptr);
        EXPECT_EQ(executor.batch_stream_processor_->draft_input_policy_.multimodal_shift_mode,
                  mtp::MultimodalShiftMode::NONE);
        EXPECT_FALSE(executor.batch_stream_processor_->draft_input_policy_.has_prepare_draft_prefill_hook);

        auto stream   = make_middle_mm_stream(params.model_config_);
        auto plan_res = executor.buildPlan(StreamGroups({stream}), {}, false);
        ASSERT_TRUE(plan_res.ok());
        EXPECT_TRUE(plan_res->has_middle_chunk);
        EXPECT_FALSE(plan_res->draft_shifted_multimodal.has_value());
    }

    // Case 2: Stage 0 with py_sp_model declaring PYTHON_HOOK sets policy and omits draft_shifted_multimodal.
    {
        auto params        = make_pp2_stage0_params();
        params.py_sp_model = scope["hook_model"];
        auto       propose = makeMtpProposeParams(params);
        PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, propose.get());
        EXPECT_EQ(executor.batch_stream_processor_->draft_input_policy_.multimodal_shift_mode,
                  mtp::MultimodalShiftMode::PYTHON_HOOK);
        EXPECT_TRUE(executor.batch_stream_processor_->draft_input_policy_.has_prepare_draft_prefill_hook);

        auto stream   = make_middle_mm_stream(params.model_config_);
        auto plan_res = executor.buildPlan(StreamGroups({stream}), {}, false);
        ASSERT_TRUE(plan_res.ok());
        EXPECT_TRUE(plan_res->has_middle_chunk);
        EXPECT_FALSE(plan_res->draft_shifted_multimodal.has_value());
    }

    // Case 3: Stage 0 with py_sp_model=None (real PP serving) honors sp_config.sp_multimodal_shift_mode.
    {
        auto params                               = make_pp2_stage0_params();
        params.sp_config.sp_multimodal_shift_mode = "none";
        PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, nullptr);
        EXPECT_EQ(executor.batch_stream_processor_->draft_input_policy_.multimodal_shift_mode,
                  mtp::MultimodalShiftMode::NONE);

        auto stream   = make_middle_mm_stream(params.model_config_);
        auto plan_res = executor.buildPlan(StreamGroups({stream}), {}, false);
        ASSERT_TRUE(plan_res.ok());
        EXPECT_TRUE(plan_res->has_middle_chunk);
        EXPECT_FALSE(plan_res->draft_shifted_multimodal.has_value());
    }

    // Case 4: Default Stage 0 policy (SHIFT_AFTER_TARGET) builds draft_shifted_multimodal for middle chunk.
    {
        auto       params = make_pp2_stage0_params();
        PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, nullptr);
        EXPECT_EQ(executor.batch_stream_processor_->draft_input_policy_.multimodal_shift_mode,
                  mtp::MultimodalShiftMode::SHIFT_AFTER_TARGET);

        auto stream   = make_middle_mm_stream(params.model_config_);
        auto plan_res = executor.buildPlan(StreamGroups({stream}), {}, false);
        ASSERT_TRUE(plan_res.ok());
        EXPECT_TRUE(plan_res->has_middle_chunk);
        EXPECT_TRUE(plan_res->draft_shifted_multimodal.has_value());
    }

    // Case 5 (M1 Polish #2): py_sp_model without explicit get_draft_input_policy still preserves sp_multimodal_shift_mode.
    {
        py::exec(R"(
class NoPolicyModel:
    pass
no_policy_model = NoPolicyModel()
)",
                 py::globals(),
                 scope);
        auto params                               = make_pp2_stage0_params();
        params.py_sp_model                        = scope["no_policy_model"];
        params.sp_config.sp_multimodal_shift_mode = "none";
        PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, nullptr);
        EXPECT_EQ(executor.batch_stream_processor_->draft_input_policy_.multimodal_shift_mode,
                  mtp::MultimodalShiftMode::NONE);
    }

    // Case 6: SKIP_MIDDLE_CHUNK_SHIFT combined with is_multimodal fails eagerly at policy assembly.
    {
        auto params                               = make_pp2_stage0_params();
        params.sp_config.sp_multimodal_shift_mode = "skip_middle_chunk_shift";
        EXPECT_THROW(PPExecutor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, nullptr), std::exception);
    }
}

TEST_F(PPExecutorTpTest, PPExecutorAllowsDFlashAndConsumesPythonOwnedDraftTokens) {
    auto main_mod = py::module_::import("__main__");
    if (!py::hasattr(main_mod, "PyModelInitResources")) {
        py::class_<torch_ext::PyModelInitResources>(main_mod, "PyModelInitResources");
    }
    if (!py::hasattr(main_mod, "PyDraftInitResources")) {
        py::class_<torch_ext::PyDraftInitResources>(main_mod, "PyDraftInitResources")
            .def_readonly("max_target_n_blocks", &torch_ext::PyDraftInitResources::max_target_n_blocks)
            .def_readonly("shared_target_kv_aliased", &torch_ext::PyDraftInitResources::shared_target_kv_aliased)
            .def_readonly("is_commit_wrapper", &torch_ext::PyDraftInitResources::is_commit_wrapper);
    }
    py::dict scope;
    py::exec(R"(
class OwnedDFlashDraftModel:
    def initialize(self, _resources):
        return True

    def forward(self, inputs, fmha_impl=None):
        return None

    def forward_propose(self, inputs, fmha_impl=None):
        return None

    def forward_commit(self, inputs, fmha_impl=None):
        return None

    def get_speculative_capabilities(self):
        return {
            "owns_draft_sampling": True,
            "skips_lm_head_on_propose": True,
        }
dflash_model = OwnedDFlashDraftModel()
)",
             py::globals(),
             scope);

    auto params                        = makeStageParams(2, SP_TYPE_DFLASH);
    params.sp_config.gen_num_per_cycle = 3;
    params.py_sp_model                 = scope["dflash_model"];
    auto       propose                 = makeMtpProposeParams(params);
    PPExecutor executor(params, nullptr, /*warm_up=*/false, nullptr, nullptr, propose.get());
    EXPECT_TRUE(executor.is_block_draft_);
    EXPECT_TRUE(executor.is_dflash_);
    EXPECT_TRUE(executor.draft_caps_.owns_draft_sampling);
}

}  // namespace rtp_llm
