#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include <pybind11/embed.h>
#include <torch/extension.h>
#include "torch/all.h"
#include "rtp_llm/cpp/cache/connector/AsyncContext.h"

#define private public
#define protected public
#include "rtp_llm/cpp/engine_base/EngineInitParams.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/engine_base/schedulers/PPScheduler.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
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
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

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

/** Snapshot inputs before later forwards and TP broadcasts reuse their storage. */
GptModelInputs snapshotInput(const GptModelInputs& input) {
    auto copy = input;
    for (auto* tensor : {&copy.combo_tokens,
                         &copy.input_lengths,
                         &copy.sequence_lengths,
                         &copy.prefix_lengths,
                         &copy.lm_output_indexes,
                         &copy.combo_position_ids,
                         &copy.last_hidden_states,
                         &copy.request_id,
                         &copy.request_pd_separation,
                         &copy.cache_keys}) {
        if (tensor->defined()) {
            auto snapshot = torch::empty_like(*tensor, tensor->options().pinned_memory(tensor->is_pinned()));
            snapshot.copy_(*tensor);
            *tensor = std::move(snapshot);
        }
    }
    return copy;
}

class DeferredCacheLoad: public AsyncContext {
public:
    void waitDone() override {}
    bool done() const override {
        return ready;
    }
    bool success() const override {
        return true;
    }

    bool ready = false;
};

class RecordingDraftModel: public ModelBase {
public:
    GptModelOutputs
    forwardPP(const GptModelInputs& input, const PPIntermediateTensors*, PPIntermediateTensors*) override {
        return forward(input);
    }

    GptModelOutputs forward(const GptModelInputs& input) override {
        if (on_forward) {
            on_forward();
        }
        inputs.push_back(snapshotInput(input));
        const auto step    = static_cast<int64_t>(inputs.size() - 1);
        const auto rows    = input.combo_tokens.numel();
        const auto options = torch::TensorOptions(torch::kFloat32).device(torch::kCUDA);
        if (!hidden_buffer.defined() || hidden_buffer.size(0) < rows) {
            hidden_buffer = torch::empty({rows, 4}, options);
        }
        hidden_buffer.narrow(0, 0, rows).copy_(torch::arange(rows * 4, options).reshape({rows, 4}) + step * 100);
        if (input.last_hidden_states.defined()) {
            EXPECT_TRUE(torch::equal(input.last_hidden_states, inputs.back().last_hidden_states));
        }
        GptModelOutputs output;
        output.all_hidden_states = hidden_buffer.narrow(0, 0, rows).narrow(1, 0, 2);
        const int64_t logit_rows = next_tokens.empty() ? input.input_lengths.numel() : next_tokens.size();
        output.logits            = torch::zeros({logit_rows, 64}, options);
        for (int64_t row = 0; row < logit_rows; ++row) {
            output.logits[row][next_tokens.empty() ? 10 + step * 2 + row : next_tokens[row]] = 100;
        }
        if (invalid_logits) {
            output.logits = output.logits.narrow(0, 0, 0);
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

    std::vector<GptModelInputs> inputs;
    std::vector<int64_t>        hidden_requests;
    std::vector<int64_t>        last_hidden_requests;
    /** Script target logits while keeping real sampling, verification and dispatch in the test. */
    std::vector<int32_t>  next_tokens;
    std::function<void()> on_forward;
    torch::Tensor         hidden_buffer;
    bool                  invalid_logits    = false;
    bool                  expose_mtp_hidden = true;
};

class RecordingCPTargetModel: public RecordingDraftModel {
public:
    RecordingCPTargetModel(bool cp_enabled, int rank): cp_enabled_(cp_enabled), rank_(rank) {}

    GptModelOutputs
    forwardPP(const GptModelInputs& input, const PPIntermediateTensors*, PPIntermediateTensors*) override {
        auto output = RecordingDraftModel::forward(input);
        hidden_buffer.add_(rank_ * 1000);
        if (cp_enabled_) {
            /** Match CP's CPU length mutation while retaining the storage used by the target forward. */
            target_input_lengths                = input.input_lengths;
            const auto           global_lengths = tensorToVector<int32_t>(target_input_lengths);
            std::vector<int32_t> local_lengths;
            int64_t              local_rows = 0;
            for (auto length : global_lengths) {
                /** CP2 pads to four tokens before assigning two chunks per rank. */
                const auto local_length = ((length + 3) / 4) * 2;
                local_lengths.push_back(local_length);
                local_rows += local_length;
            }
            target_input_lengths.copy_(intTensor(local_lengths));
            hidden_buffer = hidden_buffer.narrow(0, 0, local_rows);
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

class RecordingDSparkModel: public ModelBase {
public:
    explicit RecordingDSparkModel(int64_t propose_step, int32_t first_token = 100):
        propose_step_(propose_step), first_token_(first_token) {}

    GptModelOutputs
    forwardPP(const GptModelInputs& input, const PPIntermediateTensors*, PPIntermediateTensors*) override {
        return forward(input);
    }

    GptModelOutputs forward(const GptModelInputs& input) override {
        if (on_forward) {
            on_forward();
        }
        inputs.push_back(snapshotInput(input));

        GptModelOutputs output;
        if (input.dspark_call_phase == DSparkCallPhase::PROPOSE) {
            const auto batch_size = input.input_lengths.numel();
            output.draft_tokens   = torch::arange(first_token_,
                                                first_token_ + batch_size * propose_step_,
                                                torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA))
                                      .reshape({batch_size, propose_step_});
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

    int64_t                     propose_step_;
    int32_t                     first_token_;
    std::function<void()>       on_forward;
    std::vector<GptModelInputs> inputs;
};

class ScriptedDSparkModel: public RecordingDSparkModel {
public:
    explicit ScriptedDSparkModel(torch::Tensor proposals): RecordingDSparkModel(3), proposals_(std::move(proposals)) {}

    GptModelOutputs forward(const GptModelInputs& input) override {
        auto output = RecordingDSparkModel::forward(input);
        if (input.dspark_call_phase == DSparkCallPhase::PROPOSE) {
            output.draft_tokens = proposals_;
        }
        return output;
    }

private:
    torch::Tensor proposals_;
};

class RecordingLogitsProcessor: public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t start, size_t finish) override {
        process_intervals.emplace_back(start, finish);
        return process_error;
    }

    ErrorResult<int> prepareSpeculative(const SpecLogitsProcessorRequest& request) override {
        ++verify_calls;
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

    std::vector<torch::Tensor>             committed_tokens;
    std::vector<std::pair<size_t, size_t>> process_intervals;
    int                                    verify_calls = 0;
    std::function<void()>                  on_update;
    bool                                   mtp_supported = true;
    std::optional<ErrorInfo>               process_error;
    std::optional<ErrorInfo>               verify_error;
    std::optional<ErrorInfo>               update_error;
};

class InMemoryP2PWork final: public P2PWork {
public:
    explicit InMemoryP2PWork(torch::Tensor tensor): tensor_(std::move(tensor)) {}

    /** The test transport copies CPU tensors before returning the ticket. */
    void wait() override {}

private:
    torch::Tensor tensor_;
};

class InMemoryPPTransport: public PPTransport {
public:
    std::unique_ptr<PPCommTicket> asyncSend(const torch::Tensor& tensor) override {
        sent_tensors.push_back(tensor.clone());
        return std::make_unique<PPCommTicket>(std::make_unique<InMemoryP2PWork>(tensor));
    }

    std::unique_ptr<PPCommTicket> asyncReceive(torch::Tensor& tensor) override {
        tensor.copy_(received_tensors.at(receive_index++));
        return std::make_unique<PPCommTicket>(std::make_unique<InMemoryP2PWork>(tensor));
    }

    std::vector<torch::Tensor> received_tensors;
    std::vector<torch::Tensor> sent_tensors;
    size_t                     receive_index = 0;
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

private:
    py::module_                             ops_;
    std::vector<std::vector<torch::Tensor>> broadcasts_;
    bool                                    replay_ = false;
    size_t                                  cursor_ = 0;
};

}  // namespace

class PPBatchStreamProcessorTest: public DeviceTestBase {
protected:
    static ModelConfig makeModelConfig() {
        ModelConfig model_config{};
        model_config.max_seq_len               = 32;
        model_config.vocab_size                = 64;
        model_config.input_vocab_size          = 64;
        model_config.num_layers                = 1;
        model_config.hidden_size               = 4;
        model_config.attn_config.head_num      = 2;
        model_config.attn_config.kv_head_num   = 2;
        model_config.attn_config.size_per_head = 2;
        return model_config;
    }

    /** Individual stage tests initialize the fields normally owned by sampleTokens(). */
    static PPExecutionResult makeInitializedResult(const PPSamplingPlan& plan) {
        PPExecutionResult result;
        const auto        stream_count = plan.request_ids.size(0);
        result.request_ids             = plan.request_ids.to(torch::kCPU).contiguous();
        result.request_errors.assign(stream_count, ErrorInfo::OkStatus());
        result.prompt_logits.resize(stream_count);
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
            mtp_params->emplace_back(std::move(draft));
        }
        return std::make_unique<ProposeModelEngineInitParams>(
            params.sp_config.type, params.sp_config.gen_num_per_cycle, std::move(mtp_params));
    }

    static GenerateStreamPtr makeStream(const ResourceContext& resource_context,
                                        const ModelConfig&     model_config,
                                        int64_t                request_id,
                                        std::vector<int32_t>   input_ids,
                                        int32_t                num_return_sequences) {
        auto input                                   = std::make_shared<GenerateInput>();
        input->request_id                            = request_id;
        input->input_ids                             = intTensor(std::move(input_ids));
        input->generate_config                       = std::make_shared<GenerateConfig>();
        input->generate_config->num_return_sequences = num_return_sequences;

        RuntimeConfig runtime_config;
        auto          stream =
            std::make_shared<NormalGenerateStream>(input, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    }
};

TEST_F(PPBatchStreamProcessorTest, StageWithProposeParamsBuildsOnlyFirstConfiguredMtpModel) {
    auto params                            = makeMtpParams(2);
    params.parallelism_config.pp_rank      = 1;
    params.parallelism_config.world_rank   = 1;
    params.parallelism_config.world_size   = 2;
    auto                propose_params     = makeMtpProposeParams(params, 2);
    std::vector<size_t> constructed_models = {};
    struct FactoryReset {
        ~FactoryReset() {
            PPExecutor::test_model_factory = nullptr;
        }
    } factory_reset;
    PPExecutor::test_model_factory = [&constructed_models](const GptModelInitParams& init_params) {
        constructed_models.push_back(init_params.model_id);
        return std::make_unique<RecordingDraftModel>();
    };

    PPExecutor executor(params, nullptr, false, MlaOpsType::AUTO, nullptr, nullptr, propose_params.get());

    EXPECT_EQ(constructed_models, (std::vector<size_t>{0, 1}));
}

TEST_F(PPBatchStreamProcessorTest, NonOwnerStageKeepsSpEnabledWithoutBuildingDraftModel) {
    auto params                            = makeMtpParams(2);
    params.parallelism_config.pp_rank      = 0;
    params.parallelism_config.world_rank   = 0;
    params.parallelism_config.world_size   = 2;
    std::vector<size_t> constructed_models = {};
    struct FactoryReset {
        ~FactoryReset() {
            PPExecutor::test_model_factory = nullptr;
        }
    } factory_reset;
    PPExecutor::test_model_factory = [&constructed_models](const GptModelInitParams& init_params) {
        constructed_models.push_back(init_params.model_id);
        return std::make_unique<RecordingDraftModel>();
    };

    PPExecutor executor(params, nullptr, false);

    EXPECT_EQ(constructed_models, (std::vector<size_t>{0}));
    EXPECT_TRUE(executor.sp_enabled_);
    EXPECT_TRUE(executor.batch_stream_processor_->sp_enabled_);
    EXPECT_EQ(executor.draft_model_, nullptr);
}

TEST_F(PPBatchStreamProcessorTest, DraftChainUsesEachForwardHiddenAndPreservesTargetInput) {
    for (bool expose_mtp_hidden : {false, true}) {
        SCOPED_TRACE(expose_mtp_hidden);
        auto       params = makeMtpParams(3);
        PPExecutor executor(params, nullptr, true);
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

        const auto proposed = executor.runDraftStep(
            target_input, torch::Tensor(), target_hidden, intTensor({2, 5}).reshape({2, 1}), intTensor({1, 1}), false);
        ASSERT_EQ(recorded->inputs.size(), 3u);
        EXPECT_EQ(recorded->hidden_requests, (std::vector<int64_t>{5, 2, 2}));
        EXPECT_TRUE(proposed.device().is_cpu());
        EXPECT_EQ(proposed.scalar_type(), torch::kInt32);
        EXPECT_TRUE(torch::equal(proposed, intTensor({10, 12, 14, 11, 13, 15}).reshape({2, 3})));
        EXPECT_TRUE(torch::equal(recorded->inputs.front().last_hidden_states, target_hidden));
        for (int64_t step = 1; step < 3; ++step) {
            const auto& input = recorded->inputs[step];
            EXPECT_TRUE(torch::equal(input.combo_tokens.cpu(), proposed.select(1, step - 1)));
            EXPECT_FALSE(input.request_id.defined());
            EXPECT_FALSE(input.request_pd_separation.defined());
            EXPECT_FALSE(input.cache_keys.defined());
            auto expected_hidden = step == 1 ? torch::tensor({{4.f, 5.f, 6.f, 7.f}, {16.f, 17.f, 18.f, 19.f}}) :
                                               torch::arange(8, torch::kFloat32).reshape({2, 4}) + 100;
            EXPECT_TRUE(torch::equal(input.last_hidden_states.cpu(), expected_hidden.narrow(1, 0, hidden_width)));
        }
        EXPECT_EQ(tensorToVector<int32_t>(target_input.combo_tokens), (std::vector<int32_t>{0, 1, 0, 3, 4}));
        EXPECT_EQ(tensorToVector<int32_t>(target_input.input_lengths), (std::vector<int32_t>{2, 3}));
        EXPECT_EQ(tensorToVector<int32_t>(target_input.prefix_lengths), (std::vector<int32_t>{3, 5}));
        EXPECT_TRUE(torch::equal(target_hidden.cpu(),
                                 torch::arange(20, torch::kFloat32).reshape({5, 4}).narrow(1, 0, hidden_width)));
    }
}

TEST_F(PPBatchStreamProcessorTest, DSparkPrefillCommitKeepsFailedRows) {
    for (int failed_rows : {1, 2}) {
        SCOPED_TRACE(failed_rows);
        auto params                              = makeMtpParams(3);
        params.sp_config.type                    = SP_TYPE_DSPARK;
        params.sp_config.sp_dspark_mask_token_id = 63;
        params.pd_sep_config.role_type           = RoleType::PREFILL;
        PPExecutor executor(params, nullptr, true);
        auto       draft      = std::make_unique<RecordingDSparkModel>(3);
        auto*      recorded   = draft.get();
        executor.draft_model_ = std::move(draft);

        GptModelInputs target_input;
        target_input.combo_tokens          = intTensor({1, 2, 3, 4, 5});
        target_input.input_lengths         = intTensor({2, 3});
        target_input.prefix_lengths        = intTensor({5, 9});
        target_input.sequence_lengths      = intTensor({});
        target_input.lm_output_indexes     = intTensor({1, 4});
        target_input.request_id            = torch::tensor({101, 202}, torch::kInt64);
        target_input.request_pd_separation = torch::ones({2}, torch::kBool);
        target_input.cache_keys            = torch::ones({2, 2}, torch::kInt64);
        const auto target_hidden =
            torch::arange(20, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)).reshape({5, 4});
        PPExecutionResult result;
        result.new_token_ids     = intTensor({20, 21}).reshape({2, 1});
        result.new_token_lengths = intTensor({1, 1});
        result.request_errors.resize(2);
        for (int row = 2 - failed_rows; row < 2; ++row) {
            result.request_errors[row] = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "draft row failed");
        }
        executor.fillFailedDraftRows(result);
        const auto proposed = executor.runDraftStep(
            target_input, torch::Tensor(), target_hidden, result.new_token_ids, result.new_token_lengths, false);

        ASSERT_EQ(recorded->inputs.size(), 1u);
        const auto& commit = recorded->inputs.front();
        EXPECT_EQ(commit.dspark_call_phase, DSparkCallPhase::COMMIT);
        EXPECT_FALSE(commit.is_target_verify);
        EXPECT_TRUE(torch::equal(commit.combo_tokens, target_input.combo_tokens));
        EXPECT_TRUE(torch::equal(commit.input_lengths, target_input.input_lengths));
        EXPECT_TRUE(torch::equal(commit.prefix_lengths, target_input.prefix_lengths));
        EXPECT_TRUE(torch::equal(commit.lm_output_indexes, target_input.lm_output_indexes));
        EXPECT_TRUE(torch::equal(commit.last_hidden_states, target_hidden));
        EXPECT_TRUE(torch::equal(commit.request_id, target_input.request_id));
        EXPECT_TRUE(torch::equal(commit.request_pd_separation, target_input.request_pd_separation));
        EXPECT_TRUE(torch::equal(commit.cache_keys, target_input.cache_keys));
        EXPECT_FALSE(proposed.defined());
        EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids), (std::vector<int32_t>{failed_rows == 2 ? 0 : 20, 0}));
        EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{1, 1}));
        for (int row = 0; row < 2; ++row) {
            EXPECT_EQ(result.request_errors[row].hasError(), row >= 2 - failed_rows);
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, DSparkProposalContractRejectsMalformedOutputAndPacksStridedTokens) {
    const auto options = torch::TensorOptions(torch::kInt32).device(torch::kCUDA);
    const auto strided = torch::arange(6, options).reshape({3, 2}).transpose(0, 1);
    ASSERT_FALSE(strided.is_contiguous());
    const std::vector<std::pair<std::string, torch::Tensor>> cases{
        {"strided", strided},
        {"undefined", torch::Tensor()},
        {"wrong_dtype", strided.to(torch::kInt64)},
        {"wrong_rank", strided.flatten()},
        {"wrong_batch", torch::zeros({1, 3}, options)},
        {"wrong_width", torch::zeros({2, 2}, options)},
    };
    for (const auto& [name, proposals] : cases) {
        SCOPED_TRACE(name);
        auto params                              = makeMtpParams(3);
        params.sp_config.type                    = SP_TYPE_DSPARK;
        params.sp_config.sp_dspark_mask_token_id = 63;
        params.pd_sep_config.role_type           = RoleType::DECODE;
        PPExecutor executor(params, nullptr, true);
        auto       draft      = std::make_unique<ScriptedDSparkModel>(proposals);
        auto*      recorded   = draft.get();
        executor.draft_model_ = std::move(draft);
        GptModelInputs verify;
        verify.combo_tokens      = torch::arange(8, torch::kInt32);
        verify.input_lengths     = intTensor({4, 4});
        verify.prefix_lengths    = intTensor({5, 9});
        verify.sequence_lengths  = intTensor({});
        verify.lm_output_indexes = torch::arange(8, torch::kInt32);
        verify.is_target_verify  = true;
        const auto hidden        = torch::zeros({8, 4}, options.dtype(torch::kFloat32));
        const auto confirmed     = intTensor({11, 12, 13, 14, 21, 22, 23, 24}).reshape({2, 4});
        if (name == "strided") {
            auto result = executor.runDraftStep(verify, torch::Tensor(), hidden, confirmed, intTensor({1, 4}), true);
            EXPECT_TRUE(result.device().is_cpu());
            EXPECT_TRUE(result.is_contiguous());
            EXPECT_EQ(result.scalar_type(), torch::kInt32);
            EXPECT_EQ(result.sizes().vec(), (std::vector<int64_t>{2, 3}));
            EXPECT_EQ(tensorToVector<int32_t>(result), (std::vector<int32_t>{0, 2, 4, 1, 3, 5}));
        } else {
            try {
                (void)executor.runDraftStep(verify, torch::Tensor(), hidden, confirmed, intTensor({1, 4}), true);
                FAIL() << "malformed proposals were published";
            } catch (const std::runtime_error& error) {
                EXPECT_NE(std::string(error.what()).find("PP DSpARK proposal must be int32"), std::string::npos);
            }
        }
        ASSERT_EQ(recorded->inputs.size(), 2u);
        EXPECT_EQ(recorded->inputs.front().dspark_call_phase, DSparkCallPhase::COMMIT);
        EXPECT_EQ(recorded->inputs.back().dspark_call_phase, DSparkCallPhase::PROPOSE);
    }
}

TEST_F(PPBatchStreamProcessorTest, OrdinaryTailReturnsModelHiddenWithoutMtpNormalization) {
    auto params           = makeMtpParams(3);
    params.sp_config.type = SP_TYPE_NONE;
    PPExecutor head(params, nullptr, true);
    params.parallelism_config.pp_rank    = 1;
    params.parallelism_config.world_rank = 1;
    PPExecutor tail(params, nullptr, false);
    auto       target   = std::make_unique<RecordingDraftModel>();
    auto*      recorded = target.get();
    tail.setModel(std::move(target));
    auto stream                         = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2, 3}, 0);
    stream->generateConfig()->do_sample = false;
    stream->generateConfig()->return_all_hidden_states = true;
    stream->setReturnLastHiddenStates(true);
    auto plan = head.buildPlan(StreamGroups({stream}), {});
    ASSERT_TRUE(plan.ok()) << plan.status().ToString();
    ASSERT_TRUE(plan->output_config.return_all_hidden_states);
    auto  transport = std::make_unique<InMemoryPPTransport>();
    auto* wire      = transport.get();
    for (const auto& payload : {pp_serialization::serializePlan(plan.value(), false),
                                pp_serialization::serializeTensorsMetadata(PPIntermediateTensors{})}) {
        transport->received_tensors.push_back(torch::tensor({payload.numel()}, torch::kInt64));
        transport->received_tensors.push_back(payload);
    }
    tail.transport_ = std::move(transport);

    ASSERT_TRUE(tail.process(ScheduleOutput{}).ok());
    ASSERT_EQ(recorded->inputs.size(), 1u);
    EXPECT_TRUE(recorded->hidden_requests.empty());
    ASSERT_EQ(wire->sent_tensors.size(), 2u);
    const auto result = pp_serialization::deserializeExecutionResult(wire->sent_tensors.back());
    ASSERT_TRUE(result.all_hidden_states.defined());
    EXPECT_TRUE(torch::equal(result.all_hidden_states, recorded->hidden_buffer.narrow(1, 0, 2).cpu()));
    EXPECT_FALSE(result.new_token_lengths.defined());
    EXPECT_FALSE(result.propose_token_ids.defined());
}

struct DraftSyncCase {
    std::string     name;
    SpeculativeType type;
    bool            cp_enabled;
    bool            is_verify;
    bool            fake;
    bool            all_failed;
    bool            intermediate_chunk = false;
};

class PPDraftSyncTest: public PPBatchStreamProcessorTest, public ::testing::WithParamInterface<DraftSyncCase> {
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

TEST_P(PPDraftSyncTest, PreservesGlobalInputsLocalHiddenAndAcceptedRows) {
    const auto& scenario = GetParam();
    const auto  type     = scenario.type;
    SCOPED_TRACE(::testing::Message() << "type=" << type << ", " << scenario.name);
    auto params                              = makeMtpParams(3);
    params.sp_config.type                    = type;
    params.sp_config.sp_dspark_mask_token_id = 63;
    params.pd_sep_config.role_type           = scenario.cp_enabled ? RoleType::PREFILL :
                                               scenario.is_verify  ? RoleType::DECODE :
                                                                     RoleType::PDFUSION;
    params.parallelism_config.tp_size        = 2;
    params.parallelism_config.pp_rank        = 1;
    params.parallelism_config.world_size     = 4;
    if (scenario.cp_enabled) {
        params.parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    }

    PPExecutionPlan plan;
    if (scenario.intermediate_chunk) {
        plan.intermediate_chunk_mask = torch::ones({3}, torch::kBool);
        plan.draft_next_token_ids = intTensor({40, 41, 42}).reshape({3, 1});
    }
    plan.is_decode                    = scenario.is_verify;
    plan.model_input.is_target_verify = scenario.is_verify;
    plan.model_input.is_fake_stream   = scenario.fake;
    plan.model_input.combo_tokens     = scenario.is_verify ? intTensor({3, 11, 12, 13, 8, 31, 32, 33, 10, 21, 22, 23}) :
                                                             intTensor({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
    plan.model_input.input_lengths    = scenario.is_verify ? intTensor({4, 4, 4}) : intTensor({3, 5, 2});
    plan.model_input.sequence_lengths = intTensor({});
    plan.model_input.prefix_lengths   = scenario.is_verify ? intTensor({2, 4, 1}) : intTensor({0, 0, 0});
    plan.model_input.lm_output_indexes = scenario.is_verify ? torch::arange(12, torch::kInt32) : intTensor({2, 7, 9});
    plan.model_input.request_id        = torch::tensor({101, 202, 303}, torch::kInt64);
    plan.model_input.request_pd_separation = torch::full({3}, scenario.cp_enabled, torch::kBool);
    plan.model_input.pd_separation         = scenario.cp_enabled;
    if (type == SP_TYPE_MTP) {
        const auto positions                = scenario.is_verify ? intTensor({2, 3, 4, 5, 4, 5, 6, 7, 1, 2, 3, 4}) :
                                                                   intTensor({0, 1, 2, 0, 1, 2, 3, 4, 0, 1});
        plan.model_input.combo_position_ids = torch::stack({positions, positions + 100}, -1).flatten();
        plan.draft_next_position_ids        = intTensor({3, 103, 5, 105, 2, 102});
    }
    std::list<GenerateStreamPtr> streams{
        makeStream(ResourceContext{}, params.model_config_, 101, {1, 2, 3}, 0),
        makeStream(ResourceContext{}, params.model_config_, 202, {4, 5, 6, 7, 8}, 0),
        makeStream(ResourceContext{}, params.model_config_, 303, {9, 10}, 0),
    };
    int row = 0;
    for (const auto& stream : streams) {
        stream->setIsContextStream(!scenario.is_verify);
        stream->generateConfig()->do_sample      = false;
        stream->generateConfig()->top_k          = 1;
        stream->generateConfig()->max_new_tokens = scenario.is_verify && row == 0 ? 2 : 20;
        ++row;
    }
    PPBatchStreamProcessor processor(
        params.model_config_, params.pd_sep_config, ProfilingDebugLoggingConfig{}, CacheConfig{}, true, type);
    plan.sampling_plan = processor.gatherSamplingPlan(StreamGroups(streams));
    if (!scenario.fake && scenario.is_verify) {
        for (int row = 0; row < 3; ++row) {
            if (scenario.all_failed || row == 1) {
                plan.sampling_plan.logits_processor_configs[row].grammar_type = "invalid";
            }
        }
    }

    /** Row 0 accepts K+1 then hits its budget; row 1 fails; row 2 retains one draft and a correction. */
    std::vector<std::vector<int32_t>> new_tokens = scenario.is_verify ?
                                                       std::vector<std::vector<int32_t>>{{11, 12}, {0}, {21, 42}} :
                                                       std::vector<std::vector<int32_t>>{{40}, {41}, {42}};
    if (scenario.fake || scenario.all_failed) {
        new_tokens.assign(3, std::vector<int32_t>(scenario.fake && scenario.is_verify ? 4 : 1, 0));
    }
    std::vector<int32_t>       new_lengths;
    std::vector<int32_t>       compact_tokens;
    std::vector<int32_t>       compact_rows;
    std::vector<int32_t>       compact_positions;
    const std::vector<int32_t> verify_prefixes{2, 4, 1};
    for (int row = 0; row < 3; ++row) {
        new_lengths.push_back(static_cast<int32_t>(new_tokens[row].size()));
        compact_tokens.insert(compact_tokens.end(), new_tokens[row].begin(), new_tokens[row].end());
        for (int32_t offset = 0; offset < new_lengths.back(); ++offset) {
            compact_rows.push_back(row * 4 + offset);
            compact_positions.push_back(verify_prefixes[row] + offset);
            compact_positions.push_back(verify_prefixes[row] + offset + 100);
        }
    }

    ReplayTpBroadcast           broadcasts;
    std::vector<size_t>         root_forward_positions;
    std::vector<GptModelInputs> root_draft_inputs;
    torch::Tensor               root_target_hidden;
    for (int rank = 0; rank < 2; ++rank) {
        SCOPED_TRACE("TP rank=" + std::to_string(rank));
        if (rank != 0) {
            broadcasts.replay();
        }
        params.parallelism_config.tp_rank    = rank;
        params.parallelism_config.world_rank = 2 + rank;
        auto       propose_params            = makeMtpProposeParams(params);
        PPExecutor tail(params, nullptr, false, MlaOpsType::AUTO, nullptr, nullptr, propose_params.get());
        tail.chunked_prefill_enabled_ = scenario.intermediate_chunk;
        tail.position_id_len_factor_ = type == SP_TYPE_MTP ? 2 : 1;
        std::vector<size_t> forward_positions;
        auto                record_forward = [&]() { forward_positions.push_back(broadcasts.position()); };
        auto                target         = std::make_unique<RecordingCPTargetModel>(scenario.cp_enabled, rank);
        auto*               target_model   = target.get();
        target->on_forward                 = record_forward;
        target->next_tokens                = scenario.is_verify ?
                                                 std::vector<int32_t>{11, 12, 13, 14, 31, 32, 33, 34, 21, 42, 23, 24} :
                                                 std::vector<int32_t>{40, 41, 42};
        tail.setModel(std::move(target));

        RecordingDraftModel*         recorded_mtp = nullptr;
        std::vector<GptModelInputs>* draft_inputs;
        if (type == SP_TYPE_DSPARK) {
            auto draft        = std::make_unique<RecordingDSparkModel>(3, 10);
            draft->on_forward = record_forward;
            draft_inputs      = &draft->inputs;
            tail.draft_model_ = std::move(draft);
        } else {
            auto draft        = std::make_unique<RecordingDraftModel>();
            draft->on_forward = record_forward;
            recorded_mtp      = draft.get();
            draft_inputs      = &draft->inputs;
            tail.draft_model_ = std::move(draft);
        }

        /** Only the root receives plan metadata; peers learn the verify phase from TP input sync. */
        const auto plan_payload = pp_serialization::serializePlan(plan, rank != 0);
        if (rank != 0) {
            EXPECT_FALSE(pp_serialization::deserializePlan(plan_payload).is_decode);
        }
        auto  transport = std::make_unique<InMemoryPPTransport>();
        auto* wire      = transport.get();
        for (const auto& payload :
             {plan_payload, pp_serialization::serializeTensorsMetadata(PPIntermediateTensors{})}) {
            transport->received_tensors.push_back(torch::tensor({payload.numel()}, torch::kInt64));
            transport->received_tensors.push_back(payload);
        }
        tail.transport_ = std::move(transport);

        ASSERT_TRUE(tail.process(ScheduleOutput{}).ok());
        ASSERT_EQ(target_model->inputs.size(), 1u);
        EXPECT_EQ(target_model->inputs[0].is_target_verify, scenario.is_verify);
        EXPECT_TRUE(torch::equal(target_model->inputs[0].input_lengths.cpu(), plan.model_input.input_lengths));
        if (scenario.intermediate_chunk) {
            // Peers receive an empty plan but must join the same draft commit
            // collectives. Only the root needs the serialized prompt lookahead.
            EXPECT_EQ(target_model->hidden_requests, (std::vector<int64_t>{-1}));
            ASSERT_EQ(draft_inputs->size(), 1u);
            EXPECT_EQ(tensorToVector<int32_t>(draft_inputs->front().combo_tokens),
                      (std::vector<int32_t>{2, 3, 40, 5, 6, 7, 8, 41, 10, 42}));
            EXPECT_TRUE(recorded_mtp->last_hidden_requests.empty());
            EXPECT_TRUE(tail.sampling_states_.empty());
            ASSERT_EQ(forward_positions.size(), 2u);
            if (rank == 0) {
                root_forward_positions = forward_positions;
                ASSERT_EQ(wire->sent_tensors.size(), 2u);
                const auto result = pp_serialization::deserializeExecutionResult(wire->sent_tensors.back());
                EXPECT_EQ(result.new_token_ids.sizes().vec(), (std::vector<int64_t>{3, 1}));
                EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{0, 0, 0}));
                EXPECT_FALSE(result.propose_token_ids.defined());
            } else {
                EXPECT_TRUE(wire->sent_tensors.empty());
                EXPECT_EQ(forward_positions, root_forward_positions);
                EXPECT_EQ(broadcasts.position(), broadcasts.size());
            }
            continue;
        }
        EXPECT_EQ(target_model->hidden_requests,
                  (std::vector<int64_t>{scenario.cp_enabled ? -1 : plan.model_input.combo_tokens.numel()}));
        ASSERT_EQ(draft_inputs->size(), scenario.cp_enabled ? 1u : type == SP_TYPE_DSPARK ? 2u : 3u);
        const auto& prefill = draft_inputs->front();
        if (rank == 0) {
            root_target_hidden = target_model->hidden_buffer.clone();
        }
        auto expected_hidden =
            scenario.cp_enabled || type == SP_TYPE_DSPARK ? target_model->hidden_buffer : root_target_hidden;
        if (scenario.is_verify && type == SP_TYPE_MTP) {
            expected_hidden = expected_hidden.index_select(0, intTensor(compact_rows).to(torch::kCUDA, torch::kLong));
        }
        EXPECT_FALSE(prefill.is_target_verify);
        EXPECT_TRUE(torch::equal(prefill.input_lengths.cpu(),
                                 scenario.is_verify && type == SP_TYPE_MTP ? intTensor(new_lengths) :
                                                                             plan.model_input.input_lengths));
        EXPECT_TRUE(torch::equal(prefill.prefix_lengths.cpu(), plan.model_input.prefix_lengths));
        EXPECT_TRUE(torch::equal(prefill.last_hidden_states, expected_hidden));
        EXPECT_TRUE(torch::equal(prefill.request_id.cpu(), plan.model_input.request_id));
        EXPECT_TRUE(torch::equal(prefill.request_pd_separation.cpu(), plan.model_input.request_pd_separation));
        for (size_t i = 1; i < draft_inputs->size(); ++i) {
            const auto& input = draft_inputs->at(i);
            EXPECT_TRUE(!input.request_id.defined() || input.request_id.numel() == 0);
            EXPECT_TRUE(!input.request_pd_separation.defined() || input.request_pd_separation.numel() == 0);
        }
        if (scenario.cp_enabled) {
            EXPECT_EQ(tensorToVector<int32_t>(target_model->target_input_lengths), (std::vector<int32_t>{2, 4, 2}));
            EXPECT_EQ(prefill.last_hidden_states.size(0), 8);
        }
        if (recorded_mtp) {
            if (scenario.cp_enabled) {
                EXPECT_TRUE(recorded_mtp->hidden_requests.empty());
                EXPECT_EQ(recorded_mtp->last_hidden_requests, (std::vector<int64_t>{3}));
            } else {
                EXPECT_TRUE(recorded_mtp->last_hidden_requests.empty());
                EXPECT_EQ(recorded_mtp->hidden_requests, (std::vector<int64_t>{prefill.combo_tokens.numel(), 3, 3}));
            }
        }
        if (type == SP_TYPE_DSPARK) {
            EXPECT_EQ(prefill.dspark_call_phase, DSparkCallPhase::COMMIT);
            EXPECT_TRUE(torch::equal(prefill.combo_tokens.cpu(), plan.model_input.combo_tokens));
            EXPECT_TRUE(torch::equal(prefill.lm_output_indexes.cpu(), plan.model_input.lm_output_indexes));
            if (!scenario.cp_enabled) {
                const auto& propose = draft_inputs->back();
                EXPECT_EQ(propose.dspark_call_phase, DSparkCallPhase::PROPOSE);
                EXPECT_FALSE(propose.is_target_verify);
                EXPECT_FALSE(propose.last_hidden_states.defined());
                EXPECT_EQ(propose.sequence_lengths.numel(), 0);
                EXPECT_EQ(tensorToVector<int32_t>(propose.input_lengths), (std::vector<int32_t>{3, 3, 3}));
                EXPECT_EQ(tensorToVector<int32_t>(propose.lm_output_indexes), (std::vector<int32_t>{0, 3, 6}));
                EXPECT_EQ(
                    tensorToVector<int32_t>(propose.combo_tokens),
                    (std::vector<int32_t>{
                        new_tokens[0].back(), 63, 63, new_tokens[1].back(), 63, 63, new_tokens[2].back(), 63, 63}));
                EXPECT_TRUE(
                    torch::equal(propose.prefix_lengths.cpu(),
                                 plan.model_input.prefix_lengths
                                     + (scenario.is_verify ? intTensor(new_lengths) : plan.model_input.input_lengths)));
            }
        } else if (scenario.is_verify) {
            EXPECT_EQ(tensorToVector<int32_t>(prefill.combo_tokens), compact_tokens);
            EXPECT_EQ(tensorToVector<int32_t>(prefill.combo_position_ids), compact_positions);
            EXPECT_TRUE(
                torch::equal(prefill.lm_output_indexes.cpu(), intTensor(new_lengths).cumsum(0).to(torch::kInt32) - 1));
        } else {
            EXPECT_EQ(
                tensorToVector<int32_t>(prefill.combo_tokens),
                (std::vector<int32_t>{2, 3, new_tokens[0][0], 5, 6, 7, 8, new_tokens[1][0], 10, new_tokens[2][0]}));
            EXPECT_EQ(
                tensorToVector<int32_t>(prefill.combo_position_ids),
                (std::vector<int32_t>{1, 101, 2, 102, 3, 103, 1, 101, 2, 102, 3, 103, 4, 104, 5, 105, 1, 101, 2, 102}));
        }
        if (type == SP_TYPE_MTP) {
            const auto cached_ends = plan.model_input.prefix_lengths
                                     + (scenario.is_verify ? intTensor(new_lengths) : plan.model_input.input_lengths);
            const auto next_positions = cached_ends + (scenario.is_verify ? 0 : 1);
            for (size_t step = 1; step < draft_inputs->size(); ++step) {
                const auto& input  = draft_inputs->at(step);
                const auto  offset = static_cast<int64_t>(step) - 1;
                EXPECT_TRUE(torch::equal(input.sequence_lengths.cpu(), cached_ends + offset));
                EXPECT_EQ(tensorToVector<int32_t>(input.input_lengths), (std::vector<int32_t>{1, 1, 1}));
                EXPECT_EQ(input.prefix_lengths.numel(), 0);
                EXPECT_TRUE(torch::equal(input.combo_position_ids.cpu(),
                                         torch::stack({next_positions, next_positions + 100}, -1).flatten() + offset));
            }
        }

        ASSERT_GE(forward_positions.size(), 2u);
        if (type == SP_TYPE_DSPARK && scenario.is_verify) {
            EXPECT_EQ(forward_positions[0], forward_positions[1]);
        } else {
            EXPECT_LT(forward_positions[0], forward_positions[1]);
        }
        if (rank == 0) {
            root_forward_positions = forward_positions;
            root_draft_inputs      = *draft_inputs;
            ASSERT_EQ(wire->sent_tensors.size(), 2u);
            const auto result = pp_serialization::deserializeExecutionResult(wire->sent_tensors.back());
            EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), new_lengths);
            ASSERT_EQ(result.new_token_ids.sizes().vec(), (std::vector<int64_t>{3, scenario.is_verify ? 4 : 1}));
            ASSERT_EQ(result.request_errors.size(), 3u);
            for (int row = 0; row < 3; ++row) {
                EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids[row].narrow(0, 0, new_lengths[row])),
                          new_tokens[row]);
                EXPECT_EQ(result.request_errors[row].hasError(),
                          !scenario.fake && scenario.is_verify && (scenario.all_failed || row == 1));
            }
            if (scenario.cp_enabled && type == SP_TYPE_DSPARK) {
                EXPECT_FALSE(result.propose_token_ids.defined());
            } else {
                EXPECT_EQ(result.propose_token_ids.sizes().vec(),
                          (std::vector<int64_t>{3, scenario.cp_enabled ? 1 : 3}));
            }
        } else {
            EXPECT_TRUE(wire->sent_tensors.empty());
            EXPECT_TRUE(tail.sampling_states_.empty());
            EXPECT_EQ(forward_positions, root_forward_positions);
            EXPECT_EQ(broadcasts.position(), broadcasts.size());
            ASSERT_EQ(draft_inputs->size(), root_draft_inputs.size());
            for (size_t i = 0; i < draft_inputs->size(); ++i) {
                const auto& peer = draft_inputs->at(i);
                const auto& root = root_draft_inputs[i];
                EXPECT_TRUE(torch::equal(peer.combo_tokens.cpu(), root.combo_tokens.cpu()));
                EXPECT_TRUE(torch::equal(peer.input_lengths.cpu(), root.input_lengths.cpu()));
                EXPECT_TRUE(torch::equal(peer.prefix_lengths.cpu(), root.prefix_lengths.cpu()));
                EXPECT_TRUE(torch::equal(peer.sequence_lengths.cpu(), root.sequence_lengths.cpu()));
                EXPECT_TRUE(torch::equal(peer.lm_output_indexes.cpu(), root.lm_output_indexes.cpu()));
                if (i > 0) {
                    ASSERT_EQ(peer.last_hidden_states.defined(), root.last_hidden_states.defined());
                    if (root.last_hidden_states.defined()) {
                        EXPECT_TRUE(torch::equal(peer.last_hidden_states.cpu(), root.last_hidden_states.cpu()));
                    }
                }
                EXPECT_EQ(peer.combo_position_ids.defined(), root.combo_position_ids.defined());
                if (root.combo_position_ids.defined()) {
                    EXPECT_TRUE(torch::equal(peer.combo_position_ids.cpu(), root.combo_position_ids.cpu()));
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    PP,
    PPDraftSyncTest,
    ::testing::Values(DraftSyncCase{"MtpCpIntermediatePrefill", SP_TYPE_MTP, true, false, false, false, true},
                      DraftSyncCase{"MtpCpFakePrefill", SP_TYPE_MTP, true, false, true, false},
                      DraftSyncCase{"MtpCpSampledPrefill", SP_TYPE_MTP, true, false, false, false},
                      DraftSyncCase{"MtpSampledPrefill", SP_TYPE_MTP, false, false, false, false},
                      DraftSyncCase{"MtpFakeVerify", SP_TYPE_MTP, false, true, true, false},
                      DraftSyncCase{"MtpVerifyCappedAndFailedRows", SP_TYPE_MTP, false, true, false, false},
                      DraftSyncCase{"MtpVerifyAllFailed", SP_TYPE_MTP, false, true, false, true},
                      DraftSyncCase{"DSparkCpFakePrefill", SP_TYPE_DSPARK, true, false, true, false},
                      DraftSyncCase{"DSparkCpSampledPrefill", SP_TYPE_DSPARK, true, false, false, false},
                      DraftSyncCase{"DSparkSampledPrefill", SP_TYPE_DSPARK, false, false, false, false},
                      DraftSyncCase{"DSparkFakeVerify", SP_TYPE_DSPARK, false, true, true, false},
                      DraftSyncCase{"DSparkVerifyCappedAndFailedRows", SP_TYPE_DSPARK, false, true, false, false},
                      DraftSyncCase{"DSparkVerifyAllFailed", SP_TYPE_DSPARK, false, true, false, true}),
    [](const ::testing::TestParamInfo<DraftSyncCase>& info) { return info.param.name; });

TEST_F(PPBatchStreamProcessorTest, RequestErrorsStillDraftAndExecutionExceptionsPropagate) {
    for (const std::string error_stage : {"initialize", "process", "update", "execute"}) {
        SCOPED_TRACE(error_stage);
        auto                         params = makeMtpParams(3);
        PPExecutor                   first_stage(params, nullptr, true);
        ResourceContext              resource_context;
        auto                         stream = makeStream(resource_context, params.model_config_, 101, {1, 2}, 0);
        std::list<GenerateStreamPtr> streams_to_prepare{stream};
        first_stage.prepareStreams(streams_to_prepare);
        auto plan = first_stage.buildPlan(StreamGroups({stream}), {});
        ASSERT_TRUE(plan.ok()) << plan.status().ToString();
        ASSERT_FALSE(plan->is_decode);
        if (error_stage == "initialize") {
            plan->sampling_plan.logits_processor_configs[0].grammar_type = "invalid";
        }

        params.pd_sep_config.role_type       = RoleType::DECODE;
        params.parallelism_config.pp_rank    = 1;
        params.parallelism_config.world_rank = 1;
        params.parallelism_config.world_size = 2;
        auto       propose_params            = makeMtpProposeParams(params);
        PPExecutor last_stage(params, nullptr, false, MlaOpsType::AUTO, nullptr, nullptr, propose_params.get());
        auto       target_model         = std::make_unique<RecordingDraftModel>();
        auto*      recorded_target      = target_model.get();
        recorded_target->invalid_logits = error_stage == "execute";
        last_stage.setModel(std::move(target_model));
        auto  draft_model       = std::make_unique<RecordingDraftModel>();
        auto* recorded_draft    = draft_model.get();
        last_stage.draft_model_ = std::move(draft_model);
        auto processor          = std::make_shared<RecordingLogitsProcessor>();
        if (error_stage == "process" || error_stage == "update") {
            if (error_stage == "update") {
                processor->on_update    = [recorded_draft]() { EXPECT_EQ(recorded_draft->inputs.size(), 3); };
                processor->update_error = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "injected processor update failure");
            } else {
                processor->process_error = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "injected processor failure");
            }
            auto& state             = last_stage.sampling_states_[101];
            state.logits_processors = {processor};
            state.cum_log_probs     = torch::zeros({1}, torch::kFloat32);
        }
        auto  transport          = std::make_unique<InMemoryPPTransport>();
        auto* recorded_transport = transport.get();
        for (const auto& object : {pp_serialization::serializePlan(plan.value(), false),
                                   pp_serialization::serializeTensorsMetadata(PPIntermediateTensors{})}) {
            transport->received_tensors.push_back(torch::tensor({object.numel()}, torch::kInt64));
            transport->received_tensors.push_back(object);
        }
        last_stage.transport_ = std::move(transport);

        if (error_stage == "execute") {
            EXPECT_THROW(static_cast<void>(last_stage.process(ScheduleOutput{})), std::exception);
            EXPECT_EQ(recorded_target->inputs.size(), 1);
            EXPECT_TRUE(recorded_draft->inputs.empty());
            EXPECT_TRUE(recorded_transport->sent_tensors.empty());
            continue;
        }

        const auto status = last_stage.process(ScheduleOutput{});
        EXPECT_TRUE(status.ok()) << status.ToString();
        EXPECT_EQ(recorded_target->inputs.size(), 1);
        EXPECT_EQ(recorded_target->hidden_requests, (std::vector<int64_t>{2}));
        ASSERT_EQ(recorded_draft->inputs.size(), 3);
        EXPECT_TRUE(torch::equal(recorded_draft->inputs[0].last_hidden_states, recorded_target->hidden_buffer));
        ASSERT_EQ(recorded_transport->sent_tensors.size(), 2);
        const auto result = pp_serialization::deserializeExecutionResult(recorded_transport->sent_tensors[1]);
        ASSERT_EQ(result.request_errors.size(), 1);
        const auto& error = result.request_errors[0];
        ASSERT_TRUE(error.hasError());
        EXPECT_EQ(error.code(),
                  error_stage == "initialize" ? ErrorCode::INVALID_PARAMS :
                  error_stage == "process"    ? ErrorCode::EXECUTION_EXCEPTION :
                                                ErrorCode::UNKNOWN_ERROR);
        EXPECT_EQ(result.new_token_lengths[0].item<int32_t>(), 1);
        if (error_stage == "initialize" || error_stage == "process") {
            EXPECT_TRUE(torch::equal(result.new_token_ids, torch::zeros_like(result.new_token_ids)));
            EXPECT_EQ(tensorToVector<int32_t>(recorded_draft->inputs[0].combo_tokens), (std::vector<int32_t>{2, 0}));
        }
        ASSERT_TRUE(result.propose_token_ids.defined());
        EXPECT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{1, 3}));
        const auto proposals_before_dispatch = stream->getSPOutputBuffer()->tokens.clone();
        stream->setPPInflight();
        ASSERT_TRUE(first_stage.batch_stream_processor_->dispatchExecutionResult(StreamGroups({stream}), result).ok());
        EXPECT_TRUE(stream->hasError());
        EXPECT_FALSE(stream->isPPInflight());
        EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2}));
        EXPECT_TRUE(torch::equal(stream->getSPOutputBuffer()->tokens, proposals_before_dispatch));
        EXPECT_EQ(processor->committed_tokens.size(), error_stage == "update" ? 1 : 0);
        EXPECT_EQ(last_stage.sampling_states_.count(101), 1);
        PPExecutionPlan cleanup;
        cleanup.finished_request_ids = {101};
        cleanup.model_input.skip_run = true;
        const auto cleanup_payload   = pp_serialization::serializePlan(cleanup, false);
        recorded_transport->received_tensors.push_back(torch::tensor({cleanup_payload.numel()}, torch::kInt64));
        recorded_transport->received_tensors.push_back(cleanup_payload);
        ASSERT_TRUE(last_stage.process(ScheduleOutput{}).ok());
        EXPECT_EQ(recorded_draft->inputs.size(), 3);
        EXPECT_TRUE(last_stage.sampling_states_.empty());
    }
}

TEST_F(PPBatchStreamProcessorTest, PrefillPublishesDraftStateForItsRoleAndAlgorithm) {
    for (int64_t count : {1, 3}) {
        for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
            for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
                SCOPED_TRACE("K=" + std::to_string(count) + ", type=" + std::to_string(type)
                             + ", role=" + std::to_string(role));
                auto params                              = makeMtpParams(count);
                params.sp_config.type                    = type;
                params.sp_config.sp_dspark_mask_token_id = 63;
                params.pd_sep_config.role_type           = role;
                auto       cache_config = test::makeSimpleMhaCacheConfig(1, 16, 4, DataType::TYPE_FP16);
                const auto draft_config = cache_config;
                cache_config.block_size_bytes += draft_config.block_size_bytes;
                cache_config.mtp_sub_configs.push_back(cache_config.mergeMTPModule(draft_config, 0, 1));
                cache_config.finalizeBlockNums(16, RuntimeConfig{});
                auto cache_manager = std::make_shared<KVCacheManager>(cache_config);
                ASSERT_TRUE(cache_manager->init());
                PPExecutor      executor(params, cache_manager, true);
                ResourceContext resource_context;
                resource_context.cache_manager = cache_manager;
                resource_context.role_type     = role;
                auto stream                    = makeStream(resource_context, params.model_config_, 101, {9, 1, 2}, 0);
                stream->generateConfig()->max_new_tokens = 20;
                stream->generateConfig()->pd_separation  = role == RoleType::PREFILL;
                stream->fakeInitKVBlock(4);
                stream->setReuseLength(1);
                std::list<GenerateStreamPtr> streams{stream};
                executor.prepareStreams(streams);
                auto plan_status = executor.buildPlan(StreamGroups(streams), {});
                ASSERT_TRUE(plan_status.ok()) << plan_status.status().ToString();
                auto plan =
                    pp_serialization::deserializePlan(pp_serialization::serializePlan(plan_status.value(), false));
                ASSERT_FALSE(plan.is_decode);
                EXPECT_EQ(tensorToVector<int32_t>(plan.model_input.input_lengths), (std::vector<int32_t>{2}));
                EXPECT_EQ(tensorToVector<int32_t>(plan.model_input.prefix_lengths), (std::vector<int32_t>{1}));
                plan.model_input.kv_block_stride_bytes = 17;
                plan.model_input.kv_scale_stride_bytes = 19;
                EXPECT_EQ(plan.model_input.pd_separation, role == RoleType::PREFILL);

                const auto target_hidden =
                    torch::arange(8, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)).reshape({2, 4});
                RecordingDraftModel*  recorded_mtp    = nullptr;
                RecordingDSparkModel* recorded_dspark = nullptr;
                if (type == SP_TYPE_DSPARK) {
                    auto draft            = std::make_unique<RecordingDSparkModel>(count, 10);
                    recorded_dspark       = draft.get();
                    executor.draft_model_ = std::move(draft);
                } else {
                    auto draft            = std::make_unique<RecordingDraftModel>();
                    recorded_mtp          = draft.get();
                    executor.draft_model_ = std::move(draft);
                }
                const int32_t vocab_offset = type == SP_TYPE_EAGLE ? 17 : 0;
                torch::Tensor d2t_map;
                if (vocab_offset) {
                    d2t_map =
                        (torch::arange(64, torch::TensorOptions(torch::kLong).device(torch::kCUDA)) + vocab_offset)
                            .remainder(64);
                }
                executor.fast_topk_sampler_ = std::make_unique<speculative::FastTopKSampler>(d2t_map);
                auto result                 = makeInitializedResult(plan.sampling_plan);
                result.new_token_ids        = intTensor({20}).reshape({1, 1});
                result.new_token_lengths    = intTensor({1});
                result.propose_token_ids    = executor.runDraftStep(plan.model_input,
                                                                 plan.draft_next_position_ids,
                                                                 target_hidden,
                                                                 result.new_token_ids,
                                                                 result.new_token_lengths,
                                                                 plan.is_decode);

                const bool    commit_only = type == SP_TYPE_DSPARK && role == RoleType::PREFILL;
                const int64_t draft_count = role == RoleType::PREFILL ? (commit_only ? 0 : 1) : count;
                if (recorded_dspark) {
                    ASSERT_EQ(recorded_dspark->inputs.size(), commit_only ? 1u : 2u);
                    const auto& commit = recorded_dspark->inputs[0];
                    EXPECT_EQ(commit.dspark_call_phase, DSparkCallPhase::COMMIT);
                    EXPECT_TRUE(torch::equal(commit.combo_tokens, plan.model_input.combo_tokens));
                    EXPECT_TRUE(torch::equal(commit.last_hidden_states, target_hidden));
                    EXPECT_TRUE(torch::equal(commit.request_id, plan.model_input.request_id));
                    EXPECT_TRUE(torch::equal(commit.request_pd_separation, plan.model_input.request_pd_separation));
                    EXPECT_TRUE(torch::equal(commit.cache_keys, plan.model_input.cache_keys));
                    if (!commit_only) {
                        const auto& propose = recorded_dspark->inputs.back();
                        EXPECT_EQ(tensorToVector<int32_t>(propose.prefix_lengths), (std::vector<int32_t>{3}));
                        EXPECT_FALSE(propose.request_id.defined());
                        EXPECT_FALSE(propose.request_pd_separation.defined());
                        EXPECT_FALSE(propose.cache_keys.defined());
                    }
                } else {
                    ASSERT_EQ(recorded_mtp->inputs.size(), draft_count);
                    EXPECT_EQ(recorded_mtp->hidden_requests.size(), static_cast<size_t>(draft_count));
                    EXPECT_EQ(tensorToVector<int32_t>(recorded_mtp->inputs[0].combo_tokens),
                              (std::vector<int32_t>{2, 20}));
                }
                const auto& draft_inputs = recorded_dspark ? recorded_dspark->inputs : recorded_mtp->inputs;
                const auto& draft_cache  = cache_manager->getMTPModuleCacheConfig(0);
                for (const auto& input : draft_inputs) {
                    EXPECT_EQ(input.kv_block_stride_bytes, draft_cache.kv_block_stride_bytes);
                    EXPECT_EQ(input.kv_scale_stride_bytes, draft_cache.kv_scale_stride_bytes);
                }
                EXPECT_EQ(plan.model_input.kv_block_stride_bytes, 17);
                EXPECT_EQ(plan.model_input.kv_scale_stride_bytes, 19);
                result =
                    pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
                if (commit_only) {
                    EXPECT_FALSE(result.propose_token_ids.defined());
                } else {
                    EXPECT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{1, draft_count}));
                }

                ASSERT_TRUE(
                    executor.batch_stream_processor_->dispatchExecutionResult(StreamGroups(streams), result).ok());
                ASSERT_FALSE(stream->hasError());
                EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{9, 1, 2, 20}));
                EXPECT_EQ(stream->getSPOutputBuffer()->propose_step, count);
                EXPECT_EQ(stream->getSPOutputBuffer()->tokens.numel(), count + 1);
                EXPECT_EQ(stream->getSPOutputBuffer()->tokens[0][0].item<int32_t>(), 20);
                std::vector<int> expected_proposals;
                if (!commit_only) {
                    expected_proposals.push_back(20);
                }
                for (int64_t step = 0; step < draft_count; ++step) {
                    expected_proposals.push_back(10 + (type == SP_TYPE_DSPARK ? step : 2 * step) + vocab_offset);
                }
                EXPECT_EQ(stream->getProposeToken(), expected_proposals);
            }
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, DecodeSamplingCommitsOnlyAcceptedTokensAndSkipsFailedRequests) {
    auto       params = makeMtpParams(3);
    PPExecutor executor(params, nullptr, true);
    executor.sampler_             = std::make_unique<Sampler>(SamplerInitParams{8, false});
    executor.speculative_sampler_ = std::make_unique<speculative::SpeculativeSampler>(torch::Tensor(), 3);
    ResourceContext resource_context;
    auto            first  = makeStream(resource_context, params.model_config_, 101, {1, 2}, 0);
    auto            second = makeStream(resource_context, params.model_config_, 202, {3, 4}, 0);
    for (const auto& stream : {first, second}) {
        stream->generateConfig()->do_sample = true;
        stream->generateConfig()->top_k     = 2;
        stream->generateConfig()->top_p     = 1.0f;
    }
    PPExecutionPlan plan;
    plan.is_decode     = true;
    plan.sampling_plan = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({first, second}));
    plan.sampling_plan.spec_do_sample.fill_(false);
    plan.model_input.combo_tokens = intTensor({2, 11, 12, 13, 4, 21, 22, 23});
    GptModelOutputs output;
    // Use probability sampling; the all-top-k=1 path always reports success.
    output.logits = torch::full(
        {8, 64}, -std::numeric_limits<float>::infinity(), torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    const std::vector<int64_t> target_tokens{11, 12, 13, 14, 29, 22, 23, 24};
    for (int64_t row = 0; row < 8; ++row) {
        output.logits[row][target_tokens[row]] = 100;
    }
    output.logits[7].fill_(-std::numeric_limits<float>::infinity());  // Unused suffix after row 4 rejects.
    PPExecutionResult result;
    executor.sampleTokens(plan, output, result);
    EXPECT_EQ(result.new_token_ids.sizes().vec(), (std::vector<int64_t>{2, 4}));
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{4, 1}));
    ASSERT_EQ(result.request_errors.size(), 2);
    EXPECT_TRUE(result.request_errors[0].ok());
    EXPECT_TRUE(result.request_errors[1].ok());
    EXPECT_FALSE(result.propose_token_ids.defined());

    auto first_processor                                = std::make_shared<RecordingLogitsProcessor>();
    auto second_processor                               = std::make_shared<RecordingLogitsProcessor>();
    executor.sampling_states_.at(101).logits_processors = {first_processor};
    executor.sampling_states_.at(202).logits_processors = {second_processor};
    executor.advanceSamplingStates(plan.sampling_plan, result);
    ASSERT_EQ(first_processor->committed_tokens.size(), 1);
    ASSERT_EQ(second_processor->committed_tokens.size(), 1);
    EXPECT_EQ(tensorToVector<int32_t>(first_processor->committed_tokens[0]), (std::vector<int32_t>{11, 12, 13, 14}));
    EXPECT_EQ(tensorToVector<int32_t>(second_processor->committed_tokens[0]), (std::vector<int32_t>{29}));

    result.request_errors[0] = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "processor failed");
    result.request_errors[1] = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "sampler generate token id failed");
    executor.advanceSamplingStates(plan.sampling_plan, result);
    EXPECT_EQ(first_processor->committed_tokens.size(), 1);
    EXPECT_EQ(second_processor->committed_tokens.size(), 1);
}

TEST_F(PPBatchStreamProcessorTest, DecodeSamplingFailureBeyondLengthCapDoesNotFailRequest) {
    for (int32_t max_new_tokens : {3, 4}) {
        SCOPED_TRACE(max_new_tokens);
        auto       params = makeMtpParams(3);
        PPExecutor executor(params, nullptr, true);
        executor.sampler_                   = std::make_unique<Sampler>(SamplerInitParams{4, false});
        executor.speculative_sampler_       = std::make_unique<speculative::SpeculativeSampler>(torch::Tensor(), 3);
        auto stream                         = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 0);
        stream->generateConfig()->do_sample = true;
        stream->generateConfig()->top_k     = 2;
        stream->generateConfig()->top_p     = 1.0f;
        stream->generateConfig()->max_new_tokens = max_new_tokens;
        PPExecutionPlan plan;
        plan.is_decode     = true;
        plan.sampling_plan = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({stream}));
        plan.sampling_plan.spec_do_sample.fill_(false);
        plan.model_input.combo_tokens = intTensor({2, 11, 12, 13});
        GptModelOutputs output;
        // One valid token per prefix row keeps probability sampling deterministic.
        output.logits = torch::full({4, 64},
                                    -std::numeric_limits<float>::infinity(),
                                    torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
        for (int64_t row = 0; row < 3; ++row) {
            output.logits[row][11 + row] = 100;
        }
        // All three proposals match. Only the bonus row fails sampling.
        output.logits[3].fill_(-std::numeric_limits<float>::infinity());
        PPExecutionResult result;
        executor.sampleTokens(plan, output, result);
        ASSERT_EQ(result.request_errors.size(), 1);
        EXPECT_EQ(result.new_token_lengths.item<int32_t>(), 4);
        EXPECT_EQ(result.request_errors[0].code(),
                  max_new_tokens == 3 ? ErrorCode::NONE_ERROR : ErrorCode::UNKNOWN_ERROR);
        executor.clipNewTokenLengths(plan.sampling_plan, result);
        EXPECT_EQ(result.new_token_lengths.item<int32_t>(), max_new_tokens);
    }
}

TEST_F(PPBatchStreamProcessorTest, DecodeRequestErrorsKeepInitializationAndVerifyFailuresBeforeSamplerFailure) {
    auto       params = makeMtpParams(3);
    PPExecutor executor(params, nullptr, true);
    executor.sampler_                   = std::make_unique<Sampler>(SamplerInitParams{12, false});
    executor.speculative_sampler_       = std::make_unique<speculative::SpeculativeSampler>(torch::Tensor(), 3);
    executor.spec_logits_verify_runner_ = std::make_unique<SpecLogitsVerifyRunner>();
    auto            first               = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 0);
    auto            second              = makeStream(ResourceContext{}, params.model_config_, 202, {3, 4}, 0);
    auto            third               = makeStream(ResourceContext{}, params.model_config_, 303, {5, 6}, 0);
    PPExecutionPlan plan;
    plan.is_decode     = true;
    plan.sampling_plan = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({first, second, third}));
    plan.sampling_plan.do_sample.fill_(true);
    plan.sampling_plan.top_k.fill_(2);
    plan.sampling_plan.top_p.fill_(1.0f);
    plan.sampling_plan.spec_do_sample.fill_(false);
    plan.sampling_plan.logits_processor_configs[0].grammar_type = "invalid";
    plan.model_input.combo_tokens = intTensor({2, 11, 12, 13, 4, 21, 22, 23, 6, 31, 32, 33});
    auto            processor     = std::make_shared<RecordingLogitsProcessor>();
    const ErrorInfo verify_error(ErrorCode::GRAMMAR_VERIFY_EXCEPTION, "injected verify failure");
    processor->verify_error = verify_error;
    auto& state             = executor.sampling_states_[202];
    state.logits_processors = {processor};
    state.cum_log_probs     = torch::zeros({1}, torch::kFloat32);
    GptModelOutputs output;
    output.logits = torch::full(
        {12, 64}, -std::numeric_limits<float>::infinity(), torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    PPExecutionResult result;
    executor.sampleTokens(plan, output, result);
    ASSERT_EQ(result.request_errors.size(), 3);
    EXPECT_EQ(result.request_errors[0].code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(result.request_errors[1].code(), verify_error.code());
    EXPECT_EQ(result.request_errors[1].ToString(), verify_error.ToString());
    EXPECT_EQ(result.request_errors[2].code(), ErrorCode::UNKNOWN_ERROR);
    EXPECT_EQ(result.request_errors[2].ToString(), "sampler generate token id failed");
    executor.advanceSamplingStates(plan.sampling_plan, result);
    EXPECT_TRUE(processor->committed_tokens.empty());
    EXPECT_EQ(result.request_errors[1].ToString(), verify_error.ToString());
}

TEST_F(PPBatchStreamProcessorTest, VerifySamplingAppliesPenaltiesAndNgramsToEachCandidatePrefix) {
    auto            params = makeMtpParams(3);
    PPExecutor      executor(params, nullptr, true);
    ResourceContext context;
    auto            first                         = makeStream(context, params.model_config_, 101, {1, 2, 1}, 0);
    auto            second                        = makeStream(context, params.model_config_, 202, {7, 8}, 0);
    first->generateConfig()->repetition_penalty   = 1.7;
    first->generateConfig()->presence_penalty     = 0.4;
    first->generateConfig()->frequency_penalty    = 0.3;
    first->generateConfig()->no_repeat_ngram_size = 2;
    for (const auto& stream : {first, second}) {
        stream->generateConfig()->do_sample = true;
        stream->generateConfig()->top_k     = 1;
    }
    const auto plan        = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({first, second}));
    const auto candidates  = intTensor({1, 2, 9, 10, 8, 8, 11, 12});
    auto       init_result = makeInitializedResult(plan);
    executor.batch_stream_processor_->initSamplingStates(plan, executor.sampling_states_, init_result);
    ASSERT_EQ(init_result.request_errors.size(), 2);
    EXPECT_FALSE(init_result.request_errors[0].hasError());
    EXPECT_FALSE(init_result.request_errors[1].hasError());
    auto logits = torch::zeros({8, 64}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    logits.select(1, 2).fill_(10);
    logits.select(1, 9).fill_(9);
    logits.select(1, 10).fill_(8);
    logits[0][2] = 100;
    auto inputs  = executor.batch_stream_processor_->gatherSamplerInputs(
        plan, PPOutputConfig{}, logits, executor.sampling_states_, true, 3, candidates);
    EXPECT_EQ(tensorToVector<int32_t>(inputs.sequence_lengths), (std::vector<int32_t>{3, 4, 5, 6, 2, 3, 4, 5}));
    const std::vector<std::vector<int32_t>> expected{{1, 2, 1},
                                                     {1, 2, 1, 2},
                                                     {1, 2, 1, 2, 9},
                                                     {1, 2, 1, 2, 9, 10},
                                                     {7, 8},
                                                     {7, 8, 8},
                                                     {7, 8, 8, 11},
                                                     {7, 8, 8, 11, 12}};
    for (int64_t row = 0; row < 8; ++row) {
        EXPECT_EQ(tensorToVector<int32_t>(inputs.token_ids[row].narrow(0, 0, expected[row].size())), expected[row]);
        if (row < 4) {
            EXPECT_EQ(inputs.no_repeat_ngram_size[row].item<int32_t>(), 2);
            EXPECT_FLOAT_EQ(inputs.repetition_penalty[row].item<float>(), 1.7);
            EXPECT_FLOAT_EQ(inputs.presence_penalty[row].item<float>(), 0.4);
            EXPECT_FLOAT_EQ(inputs.frequency_penalty[row].item<float>(), 0.3);
        }
    }
    /** Row 0 bans the repeated bigram; later rows penalize only candidates already in their prefix. */
    Sampler    sampler(SamplerInitParams{8, false});
    const auto sampled = sampler.forward(inputs);
    EXPECT_EQ(tensorToVector<int32_t>(sampled.token_ids.select(1, sampled.token_ids.size(1) - 1)),
              (std::vector<int32_t>{9, 9, 10, 2, 2, 2, 2, 2}));
}

TEST_F(PPBatchStreamProcessorTest, FirstTailProcessorReplaysPdAnchorOnlyOnce) {
    auto       params = makeMtpParams(3);
    PPExecutor executor(params, nullptr, true);
    auto       stream = makeStream(ResourceContext{}, params.model_config_, 101, {3}, 0);
    stream->update({intTensor({0}).reshape({1, 1}), 1, {}, {}, {}, {}, {}, {}, {}, {}});
    auto plan = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({stream}));
    plan.logits_processor_configs[0].grammar_type  = "regex";
    plan.logits_processor_configs[0].grammar_value = "abc";
    auto backend                                   = XGrammarBackend::create(
        xgrammar_impl::serializeTokenizerInfo(
            {"a", "b", "c", "<eos>"},
            R"({"vocab_size":4,"stop_token_ids":[3],"vocab_type":"RAW","add_prefix_space":false})"),
        GrammarConfig{});
    ASSERT_NE(backend, nullptr);
    auto previous_backend                    = LogitsProcessorFactory::grammarBackend();
    LogitsProcessorFactory::grammarBackend() = backend;
    auto init_result                         = makeInitializedResult(plan);
    executor.batch_stream_processor_->initSamplingStates(plan, executor.sampling_states_, init_result);
    executor.batch_stream_processor_->gatherSamplerInputs(
        plan, PPOutputConfig{}, torch::zeros({1, 4}), executor.sampling_states_);
    const auto first_processors = executor.sampling_states_.at(101).logits_processors;
    auto       repeated_result  = makeInitializedResult(plan);
    executor.batch_stream_processor_->initSamplingStates(plan, executor.sampling_states_, repeated_result);
    executor.batch_stream_processor_->gatherSamplerInputs(
        plan, PPOutputConfig{}, torch::zeros({1, 4}), executor.sampling_states_);
    LogitsProcessorFactory::grammarBackend() = previous_backend;
    ASSERT_EQ(init_result.request_errors.size(), 1);
    EXPECT_FALSE(init_result.request_errors[0].hasError());
    ASSERT_EQ(repeated_result.request_errors.size(), 1);
    EXPECT_FALSE(repeated_result.request_errors[0].hasError());
    const auto& processors = executor.sampling_states_.at(101).logits_processors;
    ASSERT_EQ(processors.size(), 1);
    EXPECT_EQ(processors, first_processors);
    EXPECT_EQ(processors[0]->committedOutputLen(), std::optional<int64_t>(1));
}

TEST_F(PPBatchStreamProcessorTest, RegistrationUsesSequenceOffsetAfterExistingMultiSequenceRequest) {
    auto params                                      = makeMtpParams(3);
    params.sp_config.type                            = SP_TYPE_NONE;
    params.model_config_.special_tokens.eos_token_id = 3;
    PPExecutor executor(params, nullptr, true);
    auto       existing = makeStream(ResourceContext{}, params.model_config_, 101, {3, 3}, 2);
    existing->setIsContextStream(false);
    existing->generateConfig()->random_seed = 123;
    const auto existing_plan   = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({existing}));
    auto       existing_result = makeInitializedResult(existing_plan);
    executor.batch_stream_processor_->initSamplingStates(existing_plan, executor.sampling_states_, existing_result);
    ASSERT_EQ(existing_result.request_errors.size(), 1);
    ASSERT_FALSE(existing_result.request_errors[0].hasError());
    auto&      existing_state        = executor.sampling_states_.at(101);
    const auto generator             = existing_state.generator;
    auto       processor             = std::make_shared<RecordingLogitsProcessor>();
    existing_state.logits_processors = {processor};
    existing_state.cum_log_probs.fill_(-4.0);

    auto added = makeStream(ResourceContext{}, params.model_config_, 202, {3}, 0);
    added->update({intTensor({0}).reshape({1, 1}), 1, {}, {}, {}, {}, {}, {}, {}, {}});
    added->setIsContextStream(false);
    auto plan         = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({existing, added}));
    plan.random_seeds = {999, 456};
    plan.logits_processor_configs[1].grammar_type  = "regex";
    plan.logits_processor_configs[1].grammar_value = "abc";
    auto backend                                   = XGrammarBackend::create(
        xgrammar_impl::serializeTokenizerInfo(
            {"a", "b", "c", "<eos>"},
            R"({"vocab_size":4,"stop_token_ids":[3],"vocab_type":"RAW","add_prefix_space":false})"),
        GrammarConfig{});
    ASSERT_NE(backend, nullptr);
    auto previous_backend                    = LogitsProcessorFactory::grammarBackend();
    LogitsProcessorFactory::grammarBackend() = backend;
    auto init_result                         = makeInitializedResult(plan);
    executor.batch_stream_processor_->initSamplingStates(plan, executor.sampling_states_, init_result);
    LogitsProcessorFactory::grammarBackend() = previous_backend;

    ASSERT_EQ(init_result.request_errors.size(), 2);
    EXPECT_FALSE(init_result.request_errors[0].hasError());
    EXPECT_FALSE(init_result.request_errors[1].hasError());
    EXPECT_EQ(existing_state.generator, generator);
    EXPECT_EQ(existing_state.generator.current_seed(), 123);
    ASSERT_EQ(existing_state.logits_processors.size(), 1);
    EXPECT_EQ(existing_state.logits_processors[0], processor);
    EXPECT_TRUE(processor->committed_tokens.empty());
    const auto& added_state = executor.sampling_states_.at(202);
    ASSERT_EQ(added_state.logits_processors.size(), 1);
    EXPECT_EQ(added_state.logits_processors[0]->committedOutputLen(), std::optional<int64_t>(1));
    ASSERT_TRUE(added_state.generator.defined());
    EXPECT_EQ(added_state.generator.current_seed(), 456);

    PPOutputConfig output_config;
    output_config.return_cum_log_probs = true;
    const auto inputs                  = executor.batch_stream_processor_->gatherSamplerInputs(
        plan, output_config, torch::zeros({3, 4}), executor.sampling_states_);
    EXPECT_EQ(inputs.generator[0], generator);
    EXPECT_EQ(inputs.generator[1], generator);
    EXPECT_EQ(inputs.generator[2], added_state.generator);
    EXPECT_EQ(tensorToVector<float>(inputs.cum_log_probs), (std::vector<float>{-4.0, -4.0, 0.0}));
}

TEST_F(PPBatchStreamProcessorTest, MaxTokensCapsTailProcessorAndHeadCommitAcrossRounds) {
    auto            params = makeMtpParams(3);
    PPExecutor      executor(params, nullptr, true);
    ResourceContext context;
    context.cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(context.cache_manager->init());
    auto stream = makeStream(context, params.model_config_, 101, {1, 2}, 0);
    stream->fakeInitKVBlock(4);
    std::list<GenerateStreamPtr> streams_to_prepare{stream};
    executor.prepareStreams(streams_to_prepare);
    stream->setIsContextStream(false);
    stream->generateConfig()->max_new_tokens         = 3;
    auto processor                                   = std::make_shared<RecordingLogitsProcessor>();
    executor.sampling_states_[101].logits_processors = {processor};
    for (int32_t round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);
        PPExecutionPlan plan;
        plan.sampling_plan = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({stream}));
        plan               = pp_serialization::deserializePlan(pp_serialization::serializePlan(plan, false));
        EXPECT_EQ(tensorToVector<int32_t>(plan.sampling_plan.max_tokens), (std::vector<int32_t>{5}));
        EXPECT_EQ(tensorToVector<int32_t>(plan.sampling_plan.sequence_lengths), (std::vector<int32_t>{2 + round}));

        PPExecutionResult result;
        result.request_ids       = plan.sampling_plan.request_ids;
        result.new_token_ids     = intTensor({10 + round, 11 + round, 12 + round, 13 + round}).reshape({1, 4});
        result.new_token_lengths = intTensor({round == 0 ? 1 : 4});
        result.propose_token_ids = intTensor({20, 21, 22}).reshape({1, 3});
        result.request_errors.resize(1);
        result.prompt_logits.resize(1);
        executor.clipNewTokenLengths(plan.sampling_plan, result);
        EXPECT_EQ(processor->committed_tokens.size(), round);
        executor.advanceSamplingStates(plan.sampling_plan, result);
        EXPECT_EQ(result.new_token_lengths.item<int32_t>(), round == 0 ? 1 : 2);
        ASSERT_EQ(processor->committed_tokens.size(), round + 1);
        EXPECT_EQ(tensorToVector<int32_t>(processor->committed_tokens.back()),
                  round == 0 ? (std::vector<int32_t>{10}) : (std::vector<int32_t>{11, 12}));
        stream->setPPInflight();
        ASSERT_TRUE(executor.batch_stream_processor_->dispatchExecutionResult(StreamGroups({stream}), result).ok());
        EXPECT_EQ(stream->hasEvent(StreamEvents::GenerateDone), round == 1);
        EXPECT_FALSE(stream->isPPInflight());
    }
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2, 10, 11, 12}));
}

TEST_F(PPBatchStreamProcessorTest, TailReplayFailureClearsProcessorsAndPreservesSamplingState) {
    auto params                                      = makeMtpParams(3);
    params.model_config_.special_tokens.eos_token_id = 3;
    PPExecutor executor(params, nullptr, true);
    auto       stream = makeStream(ResourceContext{}, params.model_config_, 101, {3}, 0);
    stream->update({intTensor({1}).reshape({1, 1}), 1, {}, {}, {}, {}, {}, {}, {}, {}});
    auto plan = executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({stream}));
    // The head accepted this history; only the tail's reconstructed grammar rejects it.
    plan.logits_processor_configs[0].grammar_type  = "regex";
    plan.logits_processor_configs[0].grammar_value = "abc";
    plan.random_seeds[0]                           = 123;
    auto backend                                   = XGrammarBackend::create(
        xgrammar_impl::serializeTokenizerInfo(
            {"a", "b", "c", "<eos>"},
            R"({"vocab_size":4,"stop_token_ids":[3],"vocab_type":"RAW","add_prefix_space":false})"),
        GrammarConfig{});
    ASSERT_NE(backend, nullptr);
    auto previous_backend                    = LogitsProcessorFactory::grammarBackend();
    LogitsProcessorFactory::grammarBackend() = backend;
    auto init_result                         = makeInitializedResult(plan);
    executor.batch_stream_processor_->initSamplingStates(plan, executor.sampling_states_, init_result);
    auto inputs = executor.batch_stream_processor_->gatherSamplerInputs(
        plan, PPOutputConfig{}, torch::zeros({1, 4}), executor.sampling_states_);
    LogitsProcessorFactory::grammarBackend() = previous_backend;
    auto& state                              = executor.sampling_states_.at(101);
    ASSERT_EQ(init_result.request_errors.size(), 1);
    ASSERT_TRUE(init_result.request_errors[0].hasError());
    EXPECT_EQ(init_result.request_errors[0].code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
    EXPECT_NE(init_result.request_errors[0].ToString().find("parser rejected token"), std::string::npos);
    EXPECT_TRUE(state.logits_processors.empty());
    ASSERT_TRUE(state.generator.defined());
    EXPECT_EQ(state.generator.current_seed(), 123);
    EXPECT_EQ(inputs.generator[0], state.generator);
    ASSERT_NE(inputs.logits_processor_states_ptr, nullptr);
    EXPECT_TRUE(inputs.logits_processor_states_ptr->invocations_.empty());
    EXPECT_FALSE(inputs.logits_processor_states_ptr->batchProcess(inputs)[0].has_value());
}

TEST_F(PPBatchStreamProcessorTest, TailInitializationFailurePreservesHealthyRequestsThroughDraftAndCommit) {
    for (const std::string mode : {"normal", "mtp_prefill", "mtp_decode"}) {
        for (int64_t failed_idx = 0; failed_idx < 3; ++failed_idx) {
            SCOPED_TRACE(mode);
            SCOPED_TRACE(failed_idx);
            auto params                                      = makeMtpParams(3);
            params.model_config_.special_tokens.eos_token_id = 63;
            if (mode == "normal") {
                params.sp_config.type = SP_TYPE_NONE;
            }
            PPExecutor executor(params, nullptr, true);
            PPExecutor reference(params, nullptr, true);
            for (auto* current : {&executor, &reference}) {
                current->sampler_             = std::make_unique<Sampler>(SamplerInitParams{12, false});
                current->speculative_sampler_ = std::make_unique<speculative::SpeculativeSampler>(torch::Tensor(), 3);
                current->spec_logits_verify_runner_ = std::make_unique<SpecLogitsVerifyRunner>();
            }
            ResourceContext context;
            context.cache_manager =
                std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
            ASSERT_TRUE(context.cache_manager->init());
            std::vector<GenerateStreamPtr> streams{makeStream(context, params.model_config_, 101, {1, 2}, 0),
                                                   makeStream(context, params.model_config_, 202, {3, 4}, 0),
                                                   makeStream(context, params.model_config_, 303, {5, 6}, 0)};
            for (const auto& stream : streams) {
                stream->fakeInitKVBlock(4);
            }
            std::list<GenerateStreamPtr> streams_to_prepare(streams.begin(), streams.end());
            executor.prepareStreams(streams_to_prepare);
            if (mode == "mtp_decode") {
                for (const auto& stream : streams) {
                    stream->setIsContextStream(false);
                }
            }
            const StreamGroups groups(streams_to_prepare);
            PPExecutionPlan    plan;
            plan.is_decode                  = mode == "mtp_decode";
            plan.sampling_plan              = executor.batch_stream_processor_->gatherSamplingPlan(groups);
            plan.sampling_plan.random_seeds = {123, 456, 789};
            plan.sampling_plan.top_k.fill_(4);
            plan.sampling_plan.do_sample.fill_(true);
            if (mode != "normal") {
                plan.sampling_plan.spec_do_sample.fill_(true);
            }
            plan.model_input.combo_tokens =
                plan.is_decode ? intTensor({2, 1, 2, 3, 4, 1, 2, 3, 6, 1, 2, 3}) : intTensor({1, 2, 3, 4, 5, 6});
            plan.model_input.input_lengths    = torch::full({3}, plan.is_decode ? 4 : 2, torch::kInt32);
            plan.model_input.prefix_lengths   = torch::full({3}, plan.is_decode ? 1 : 0, torch::kInt32);
            plan.model_input.sequence_lengths = intTensor({});
            plan.model_input.lm_output_indexes =
                plan.is_decode ? torch::arange(12, torch::kInt32) : intTensor({1, 3, 5});
            plan.model_input.is_target_verify                                    = plan.is_decode;
            const auto reference_plan                                            = plan;
            plan.sampling_plan.logits_processor_configs[failed_idx].grammar_type = "invalid";
            const auto sampling_rows                                             = plan.is_decode ? 12 : 3;
            const auto logits = torch::arange(64, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA))
                                    .mul_(-0.05)
                                    .repeat({sampling_rows, 1});
            auto reference_init_result = makeInitializedResult(reference_plan.sampling_plan);
            reference.batch_stream_processor_->initSamplingStates(
                reference_plan.sampling_plan, reference.sampling_states_, reference_init_result);
            ASSERT_EQ(reference_init_result.request_errors.size(), 3);
            std::vector<at::Generator>                             generators(3);
            std::vector<torch::Tensor>                             initial_rng_states;
            std::vector<std::shared_ptr<RecordingLogitsProcessor>> processors(3);
            for (int64_t idx = 0; idx < 3; ++idx) {
                EXPECT_FALSE(reference_init_result.request_errors[idx].hasError());
                initial_rng_states.push_back(
                    reference.sampling_states_.at(streams[idx]->streamId()).generator.get_state());
                if (idx != failed_idx) {
                    auto existing_plan =
                        executor.batch_stream_processor_->gatherSamplingPlan(StreamGroups({streams[idx]}));
                    existing_plan.random_seeds[0] = plan.sampling_plan.random_seeds[idx];
                    auto init_result              = makeInitializedResult(existing_plan);
                    executor.batch_stream_processor_->initSamplingStates(
                        existing_plan, executor.sampling_states_, init_result);
                    ASSERT_EQ(init_result.request_errors.size(), 1);
                    ASSERT_FALSE(init_result.request_errors[0].hasError());
                    auto& state             = executor.sampling_states_.at(streams[idx]->streamId());
                    generators[idx]         = state.generator;
                    processors[idx]         = std::make_shared<RecordingLogitsProcessor>();
                    state.logits_processors = {processors[idx]};
                }
            }
            // The failed request must first be initialized by sampleTokens, alongside existing healthy states.
            EXPECT_EQ(executor.sampling_states_.count(streams[failed_idx]->streamId()), 0);
            GptModelOutputs output;
            output.logits = logits.clone();
            PPExecutionResult result;
            executor.sampleTokens(plan, output, result);
            output.logits = logits.clone();
            PPExecutionResult expected;
            reference.sampleTokens(reference_plan, output, expected);
            ASSERT_EQ(result.request_errors.size(), 3);
            ASSERT_TRUE(result.request_errors[failed_idx].hasError());
            EXPECT_EQ(result.request_errors[failed_idx].code(), ErrorCode::INVALID_PARAMS);
            const auto                 init_error = result.request_errors[failed_idx];
            std::vector<torch::Tensor> sampled_rng_states;
            for (int64_t idx = 0; idx < 3; ++idx) {
                auto& state = executor.sampling_states_.at(streams[idx]->streamId());
                ASSERT_TRUE(state.generator.defined());
                EXPECT_EQ(state.generator.current_seed(), plan.sampling_plan.random_seeds[idx].value());
                EXPECT_EQ(result.request_errors[idx].hasError(), idx == failed_idx);
                sampled_rng_states.push_back(state.generator.get_state());
                if (idx != failed_idx) {
                    EXPECT_FALSE(torch::equal(sampled_rng_states.back(), initial_rng_states[idx]));
                    EXPECT_TRUE(
                        torch::equal(sampled_rng_states.back(),
                                     reference.sampling_states_.at(streams[idx]->streamId()).generator.get_state()));
                    EXPECT_EQ(processors[idx]->verify_calls, plan.is_decode ? 1 : 0);
                    EXPECT_EQ(processors[idx]->process_intervals.size(), plan.is_decode ? 0 : 1);
                    if (!plan.is_decode) {
                        EXPECT_EQ(processors[idx]->process_intervals[0], (std::pair<size_t, size_t>{idx, idx + 1}));
                    }
                } else {
                    generators[idx] = state.generator;
                    EXPECT_TRUE(state.logits_processors.empty());
                }
            }
            if (mode != "normal") {
                const auto target_hidden = torch::zeros({plan.model_input.combo_tokens.numel(), 4}, logits.options());
                executor.draft_model_    = std::make_unique<RecordingDraftModel>();
                executor.fast_topk_sampler_ = std::make_unique<speculative::FastTopKSampler>();
                executor.fillFailedDraftRows(result);
                result.propose_token_ids = executor.runDraftStep(plan.model_input,
                                                                 plan.draft_next_position_ids,
                                                                 target_hidden,
                                                                 result.new_token_ids,
                                                                 result.new_token_lengths,
                                                                 plan.is_decode);
                EXPECT_EQ(result.new_token_lengths[failed_idx].item<int32_t>(), 1);
                EXPECT_TRUE(torch::equal(result.new_token_ids[failed_idx],
                                         torch::zeros_like(result.new_token_ids[failed_idx])));
            }
            for (int64_t idx = 0; idx < 3; ++idx) {
                if (idx != failed_idx) {
                    EXPECT_TRUE(processors[idx]->committed_tokens.empty());
                    const auto num_new_tokens = plan.is_decode ? expected.new_token_lengths[idx].item<int32_t>() : 1;
                    EXPECT_TRUE(torch::equal(result.new_token_ids[idx].narrow(0, 0, num_new_tokens),
                                             expected.new_token_ids[idx].narrow(0, 0, num_new_tokens)));
                    if (mode != "normal") {
                        EXPECT_EQ(result.new_token_lengths[idx].item<int32_t>(), num_new_tokens);
                    }
                }
            }
            auto inputs = executor.batch_stream_processor_->gatherSamplerInputs(plan.sampling_plan,
                                                                                PPOutputConfig{},
                                                                                logits,
                                                                                executor.sampling_states_,
                                                                                plan.is_decode,
                                                                                plan.is_decode ? 3 : 0,
                                                                                plan.model_input.combo_tokens);
            for (int64_t idx = 0; idx < 3; ++idx) {
                const auto& state = executor.sampling_states_.at(streams[idx]->streamId());
                EXPECT_EQ(state.generator, generators[idx]);
                EXPECT_TRUE(torch::equal(state.generator.get_state(), sampled_rng_states[idx]));
                const auto width = plan.is_decode ? 4 : 1;
                for (int64_t offset = 0; offset < width; ++offset) {
                    EXPECT_EQ(inputs.generator[idx * width + offset], state.generator);
                    EXPECT_EQ(inputs.token_ids[idx * width + offset][0].item<int32_t>(), 1 + idx * 2);
                    EXPECT_EQ(inputs.sequence_lengths[idx * width + offset].item<int32_t>(), 2 + offset);
                }
            }

            result.cum_log_probs = torch::full({3}, -5.0, torch::kFloat32);
            executor.advanceSamplingStates(plan.sampling_plan, result);
            for (int64_t idx = 0; idx < 3; ++idx) {
                if (idx != failed_idx) {
                    ASSERT_EQ(processors[idx]->committed_tokens.size(), 1u);
                    const auto length = plan.is_decode ? result.new_token_lengths[idx].item<int32_t>() : 1;
                    EXPECT_TRUE(torch::equal(processors[idx]->committed_tokens.front(),
                                             result.new_token_ids.narrow(0, idx, 1).narrow(1, 0, length)));
                }
                EXPECT_EQ(executor.sampling_states_.at(streams[idx]->streamId()).cum_log_probs.item<float>(),
                          idx == failed_idx ? 0.0f : -5.0f);
                EXPECT_EQ(result.request_errors[idx].hasError(), idx == failed_idx);
            }
            auto received =
                pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
            for (const auto& stream : streams) {
                stream->setPPInflight();
            }
            ASSERT_TRUE(executor.batch_stream_processor_->dispatchExecutionResult(groups, received).ok());
            for (int64_t idx = 0; idx < 3; ++idx) {
                EXPECT_FALSE(streams[idx]->isPPInflight());
                EXPECT_EQ(streams[idx]->hasError(), idx == failed_idx);
                const auto committed = idx == failed_idx ? 0 :
                                       mode == "normal"  ? 1 :
                                                           result.new_token_lengths[idx].item<int32_t>();
                EXPECT_EQ(streams[idx]->seqLength(), 2 + committed);
            }
            EXPECT_EQ(streams[failed_idx]->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(streams[failed_idx]->statusInfo().ToString(), init_error.ToString());
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, RequestErrorsPreserveStagePriorityAcrossSequencesAndStateUpdate) {
    auto params           = makeMtpParams(3);
    params.sp_config.type = SP_TYPE_NONE;
    PPExecutor                           executor(params, nullptr, true);
    const std::vector<GenerateStreamPtr> streams{makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 2),
                                                 makeStream(ResourceContext{}, params.model_config_, 202, {3, 4}, 2),
                                                 makeStream(ResourceContext{}, params.model_config_, 303, {5, 6}, 1),
                                                 makeStream(ResourceContext{}, params.model_config_, 404, {7, 8}, 1),
                                                 makeStream(ResourceContext{}, params.model_config_, 505, {9, 10}, 1)};
    const StreamGroups                   groups(std::list<GenerateStreamPtr>(streams.begin(), streams.end()));
    PPExecutionPlan                      plan;
    plan.sampling_plan                      = executor.batch_stream_processor_->gatherSamplingPlan(groups);
    plan.output_config.return_cum_log_probs = true;
    const ErrorInfo init_error(ErrorCode::INVALID_PARAMS, "initialization failed");
    const ErrorInfo process_error(ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN, "second sequence processor failed");
    const ErrorInfo update_error(ErrorCode::GRAMMAR_NON_EOS_AFTER_TERMINAL, "state update failed");
    auto            result   = makeInitializedResult(plan.sampling_plan);
    result.request_errors[0] = init_error;
    std::vector<std::shared_ptr<RecordingLogitsProcessor>> processors;
    for (size_t i = 0; i < streams.size(); ++i) {
        auto processor = std::make_shared<RecordingLogitsProcessor>();
        if (i != 3) {
            processor->update_error = update_error;
        }
        processors.push_back(processor);
        auto& state             = executor.sampling_states_[streams[i]->streamId()];
        state.logits_processors = {processor};
        state.cum_log_probs     = torch::zeros({streams[i]->currentBatchSize()}, torch::kFloat32);
    }
    SamplerOutput sampled;
    sampled.token_ids     = intTensor({11, 12, 13, 14, 15, 16, 17}).reshape({7, 1});
    sampled.cum_log_probs = torch::full({7}, -5.0, torch::kFloat32);
    // A processor error on the second sequence takes precedence over a sampler
    // failure on the first sequence of the same request.
    sampled.success = torch::tensor({false, true, false, true, false, true, true}, torch::kBool);
    sampled.processor_errors.resize(7);
    sampled.processor_errors[1] = process_error;
    sampled.processor_errors[3] = process_error;
    executor.batch_stream_processor_->fillExecutionResult(plan, GptModelOutputs{}, sampled, result);
    ASSERT_EQ(result.request_errors.size(), streams.size());
    EXPECT_EQ(result.request_errors[0].code(), init_error.code());
    EXPECT_EQ(result.request_errors[1].code(), process_error.code());
    EXPECT_EQ(result.request_errors[2].code(), ErrorCode::UNKNOWN_ERROR);
    EXPECT_TRUE(result.request_errors[3].ok());
    EXPECT_TRUE(result.request_errors[4].ok());

    executor.advanceSamplingStates(plan.sampling_plan, result);
    const std::vector<ErrorInfo> expected{init_error,
                                          process_error,
                                          ErrorInfo(ErrorCode::UNKNOWN_ERROR, "sampler generate token id failed"),
                                          ErrorInfo::OkStatus(),
                                          update_error};
    auto received = pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
    ASSERT_EQ(received.request_errors.size(), expected.size());
    for (size_t i = 0; i < streams.size(); ++i) {
        EXPECT_EQ(received.request_errors[i].code(), expected[i].code());
        EXPECT_EQ(received.request_errors[i].ToString(), expected[i].ToString());
        EXPECT_EQ(processors[i]->committed_tokens.size(), i >= 3 ? 1 : 0);
        const auto& probs = executor.sampling_states_.at(streams[i]->streamId()).cum_log_probs;
        EXPECT_TRUE(torch::equal(probs, torch::full_like(probs, i == 3 ? -5.0 : 0.0)));
    }
}

TEST_F(PPBatchStreamProcessorTest, OrdinaryPpErrorsUseRequestCoordinatesWithMultipleSequences) {
    for (const std::string stage : {"initialize", "process", "update"}) {
        for (int64_t failed_idx : {0, 1}) {
            SCOPED_TRACE(stage);
            SCOPED_TRACE(failed_idx);
            auto params           = makeMtpParams(3);
            params.sp_config.type = SP_TYPE_NONE;
            PPExecutor executor(params, nullptr, true);
            executor.sampler_ = std::make_unique<Sampler>(SamplerInitParams{3, false});
            const std::vector<GenerateStreamPtr> streams{
                makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 2),
                makeStream(ResourceContext{}, params.model_config_, 202, {3, 4}, 1)};
            const StreamGroups groups(std::list<GenerateStreamPtr>{streams[0], streams[1]});
            PPExecutionPlan    plan;
            plan.sampling_plan = executor.batch_stream_processor_->gatherSamplingPlan(groups);
            plan.output_config = executor.batch_stream_processor_->gatherOutputConfig(groups);
            const ErrorInfo processor_error(ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN, "processor failed");
            const auto      healthy_idx       = 1 - failed_idx;
            auto            healthy_processor = std::make_shared<RecordingLogitsProcessor>();
            auto            failed_processor  = std::make_shared<RecordingLogitsProcessor>();
            for (int64_t idx = 0; idx < 2; ++idx) {
                if (stage == "initialize" && idx == failed_idx) {
                    plan.sampling_plan.logits_processor_configs[idx].grammar_type = "invalid";
                    continue;
                }
                auto& state             = executor.sampling_states_[streams[idx]->streamId()];
                state.logits_processors = {idx == failed_idx ? failed_processor : healthy_processor};
                state.cum_log_probs     = torch::zeros({streams[idx]->currentBatchSize()}, torch::kFloat32);
            }
            if (stage == "process") {
                failed_processor->process_error = processor_error;
            } else if (stage == "update") {
                failed_processor->update_error = processor_error;
            }
            GptModelOutputs output;
            output.logits = torch::zeros({3, 64}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
            output.logits.select(1, 10).fill_(100);
            PPExecutionResult result;
            executor.sampleTokens(plan, output, result);
            executor.advanceSamplingStates(plan.sampling_plan, result);
            EXPECT_FALSE(result.new_token_lengths.defined());
            ASSERT_EQ(result.request_errors.size(), 2);
            EXPECT_EQ(result.request_errors[failed_idx].code(),
                      stage == "initialize" ? ErrorCode::INVALID_PARAMS : processor_error.code());
            EXPECT_TRUE(result.request_errors[healthy_idx].ok());
            EXPECT_EQ(healthy_processor->committed_tokens.size(), 1);
            EXPECT_EQ(failed_processor->committed_tokens.size(), stage == "update" ? 1 : 0);

            auto received =
                pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
            for (const auto& stream : streams) {
                stream->setPPInflight();
            }
            ASSERT_TRUE(executor.batch_stream_processor_->dispatchExecutionResult(groups, received).ok());
            EXPECT_EQ(streams[failed_idx]->statusInfo().code(),
                      stage == "initialize" ? ErrorCode::INVALID_PARAMS : processor_error.code());
            EXPECT_FALSE(streams[healthy_idx]->hasError());
            for (int64_t idx = 0; idx < 2; ++idx) {
                EXPECT_FALSE(streams[idx]->isPPInflight());
                auto expected = idx == 0 ? std::vector<int>{1, 2} : std::vector<int>{3, 4};
                if (idx == healthy_idx) {
                    expected.push_back(10);
                }
                for (int row = 0; row < streams[idx]->currentBatchSize(); ++row) {
                    EXPECT_EQ(streams[idx]->completeTokenIdsVec(row), expected);
                }
            }
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, DecodeAdmissionSizesCandidatesOnlyWhenEnteringRunning) {
    for (const auto& [type, wire_count] : std::vector<std::pair<SpeculativeType, int>>{
             {SP_TYPE_MTP, 2}, {SP_TYPE_MTP, 4}, {SP_TYPE_EAGLE, 2}, {SP_TYPE_EAGLE, 4}, {SP_TYPE_DSPARK, 0}}) {
        SCOPED_TRACE("type=" + std::to_string(type) + ", wire_count=" + std::to_string(wire_count));
        for (int64_t count : {1, 3, 4}) {
            SCOPED_TRACE(count);
            auto params                                   = makeMtpParams(count);
            params.sp_config.type                         = type;
            params.sp_config.sp_dspark_mask_token_id      = 63;
            params.pd_sep_config.role_type                = RoleType::DECODE;
            params.runtime_config.max_generate_batch_size = 1;
            auto cache =
                std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
            ASSERT_TRUE(cache->init());
            PPScheduler     scheduler(params.runtime_config,
                                  params.model_config_,
                                  params.pd_sep_config,
                                  params.parallelism_config,
                                  params.model_specific_config,
                                  params.sp_config,
                                  cache);
            PPExecutor      executor(params, cache, true);
            ResourceContext resources;
            resources.cache_manager = cache;
            resources.role_type     = RoleType::DECODE;
            std::vector<GenerateStreamPtr> streams;
            for (int row = 0; row < 2; ++row) {
                auto stream = makeStream(resources, params.model_config_, 101 + row, {1, 2, 3}, 0);
                stream->generateConfig()->max_new_tokens = 16;
                stream->setReserveStep(count + 1);
                stream->generate_status_->status = StreamState::WAITING;
                ASSERT_TRUE(stream->stream_cache_resource_->initKVBlock().ok());
                stream->reportEvent(StreamEvents::LoadInitiated);
                stream->reportEvent(StreamEvents::CanRun);
                /** RPC appends only the target anchor to real history. */
                stream->setIsContextStream(false);
                stream->step();
                stream->update({intTensor({7 + row}).reshape({1, 1}), 1});
                stream->initSpeculativeHandoffPositions();
                if (type != SP_TYPE_DSPARK) {
                    std::vector<int> wire_tokens;
                    for (int idx = 0; idx < wire_count; ++idx) {
                        wire_tokens.push_back(7 + row + 10 * idx);
                    }
                    stream->setProposeToken(wire_tokens);
                    stream->setContainProposeToken(true);
                    auto buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
                    buffer->propose_step = count;
                    buffer->tokens       = intTensor(wire_tokens).reshape({1, wire_count});
                    stream->setSPOutputBuffer(buffer);
                }
                streams.push_back(stream);
            }
            const auto first                                     = streams[0];
            const auto waiting                                   = streams[1];
            const auto wire_tokens                               = waiting->getProposeToken();
            const auto wire_buffer                               = waiting->getSPOutputBuffer();
            auto       load                                      = std::make_shared<DeferredCacheLoad>();
            waiting->stream_cache_resource_->load_cache_context_ = load;
            waiting->generate_status_->status                    = StreamState::LOADING_CACHE;
            scheduler.loading_cache_streams_.push_back(waiting);
            ASSERT_TRUE(scheduler.enqueue(first).ok());

            auto scheduled = scheduler.schedule();
            ASSERT_TRUE(scheduled.ok());
            ASSERT_EQ(scheduled->streams, (std::list<GenerateStreamPtr>{first}));
            EXPECT_EQ(waiting->getStatus(), StreamState::LOADING_CACHE);
            EXPECT_EQ(waiting->getProposeToken(), wire_tokens);
            EXPECT_EQ(waiting->getSPOutputBuffer(), wire_buffer);
            std::vector<int> padded(count + 1, 0);
            padded[0] = 7;
            for (int idx = 1; idx < wire_count && idx <= count; ++idx) {
                padded[idx] = 7 + 10 * idx;
            }
            EXPECT_EQ(first->getProposeToken(), padded);
            ASSERT_NE(first->getSPOutputBuffer(), nullptr);
            EXPECT_EQ(first->getSPOutputBuffer()->propose_step, count);
            EXPECT_TRUE(first->getSPOutputBuffer()->tokens.is_pinned());
            EXPECT_EQ(first->getSPOutputBuffer()->tokens.sizes().vec(), (std::vector<int64_t>{1, count + 1}));
            EXPECT_EQ(tensorToVector<int32_t>(first->getSPOutputBuffer()->tokens), padded);
            EXPECT_EQ(first->completeTokenIdsVec(0), (std::vector<int>{1, 2, 3, 7}));
            EXPECT_EQ(first->currentExecuteTokenSize(), 1);
            EXPECT_EQ(first->reuseLength(), 3);
            EXPECT_EQ(first->getMtpTokenIndex(), 3);
            executor.prepareStreams(scheduled->streams);
            auto plan = executor.buildPlan(StreamGroups(scheduled->streams), {});
            ASSERT_TRUE(plan.ok());
            EXPECT_TRUE(plan->model_input.is_target_verify);
            EXPECT_EQ(tensorToVector<int32_t>(plan->model_input.combo_tokens), padded);

            /** The last stage replaces initial candidates with real proposals. */
            PPExecutionResult result;
            result.request_ids       = torch::tensor({first->streamId()}, torch::kInt64);
            result.new_token_lengths = intTensor({1});
            result.new_token_ids     = torch::full({1, count + 1}, 31, torch::kInt32);
            result.propose_token_ids = torch::arange(40, 40 + count, torch::kInt32).reshape({1, count});
            result.request_errors.resize(1);
            result.prompt_logits.resize(1);
            ASSERT_TRUE(
                executor.batch_stream_processor_->dispatchExecutionResult(StreamGroups(scheduled->streams), result)
                    .ok());
            const auto real_proposals    = first->getProposeToken();
            const auto real_token_buffer = first->getSPOutputBuffer()->tokens;

            /** Cache loading is done, but the batch is still full. */
            load->ready = true;
            auto next   = scheduler.schedule();
            ASSERT_TRUE(next.ok());
            ASSERT_EQ(next->streams, (std::list<GenerateStreamPtr>{first}));
            EXPECT_EQ(waiting->getStatus(), StreamState::WAITING);
            EXPECT_EQ(waiting->getProposeToken(), wire_tokens);
            EXPECT_EQ(waiting->getSPOutputBuffer(), wire_buffer);
            EXPECT_EQ(first->getProposeToken(), real_proposals);
            EXPECT_EQ(first->getSPOutputBuffer()->tokens.data_ptr<int32_t>(), real_token_buffer.data_ptr<int32_t>());

            /** Admit another handoff without overwriting the running request's proposals. */
            first->clearPPInflight();
            scheduler.max_generate_batch_size_ = 2;
            auto mixed                         = scheduler.schedule();
            ASSERT_TRUE(mixed.ok());
            ASSERT_EQ(mixed->streams, (std::list<GenerateStreamPtr>{first, waiting}));
            padded[0] = 8;
            for (int idx = 1; idx < wire_count && idx <= count; ++idx) {
                padded[idx] = 8 + 10 * idx;
            }
            EXPECT_EQ(waiting->getProposeToken(), padded);
            ASSERT_NE(waiting->getSPOutputBuffer(), nullptr);
            EXPECT_EQ(tensorToVector<int32_t>(waiting->getSPOutputBuffer()->tokens), padded);
            EXPECT_EQ(waiting->completeTokenIdsVec(0), (std::vector<int>{1, 2, 3, 8}));
            EXPECT_EQ(waiting->currentExecuteTokenSize(), 1);
            EXPECT_EQ(first->getProposeToken(), real_proposals);
            EXPECT_EQ(first->getSPOutputBuffer()->tokens.data_ptr<int32_t>(), real_token_buffer.data_ptr<int32_t>());
            EXPECT_EQ(scheduler.last_admitted_context_batch_size_, 0);
            EXPECT_EQ(scheduler.last_admitted_context_token_size_, 0);
            EXPECT_EQ(first->batch_with_prefill_times_, 0);
            EXPECT_EQ(first->batch_with_prefill_len_, 0);
            executor.prepareStreams(mixed->streams);
            auto mixed_plan = executor.buildPlan(StreamGroups(mixed->streams), {});
            ASSERT_TRUE(mixed_plan.ok());
            auto expected = real_proposals;
            expected.insert(expected.end(), padded.begin(), padded.end());
            EXPECT_EQ(tensorToVector<int32_t>(mixed_plan->model_input.combo_tokens), expected);
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, SpeculativeAdmissionPreservesPrefillAccounting) {
    for (auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
        SCOPED_TRACE(static_cast<int>(role));
        for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
            SCOPED_TRACE(type);
            auto params                                                       = makeMtpParams(3);
            params.sp_config.type                                             = type;
            params.pd_sep_config.role_type                                    = role;
            params.runtime_config.max_generate_batch_size                     = 8;
            params.runtime_config.fifo_scheduler_config.max_batch_tokens_size = 32;
            auto cache =
                std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
            ASSERT_TRUE(cache->init());
            PPScheduler     scheduler(params.runtime_config,
                                  params.model_config_,
                                  params.pd_sep_config,
                                  params.parallelism_config,
                                  params.model_specific_config,
                                  params.sp_config,
                                  cache);
            ResourceContext resources;
            resources.cache_manager = cache;
            resources.role_type     = role;
            const auto first        = makeStream(resources, params.model_config_, 101, {1, 2}, 0);
            const auto second       = makeStream(resources, params.model_config_, 102, {3, 4, 5}, 0);
            for (const auto& stream : {first, second}) {
                stream->generate_status_->status = StreamState::WAITING;
                ASSERT_TRUE(scheduler.enqueue(stream).ok());
            }
            auto scheduled = scheduler.schedule();
            ASSERT_TRUE(scheduled.ok());
            EXPECT_EQ(scheduled->streams, (std::list<GenerateStreamPtr>{first, second}));
            EXPECT_EQ(scheduler.last_admitted_context_batch_size_, 2);
            EXPECT_EQ(scheduler.last_admitted_context_token_size_, 5);
            PPScheduler::ScheduleRuntime runtime;
            scheduler.initScheduleRuntime(scheduled->streams, runtime);
            EXPECT_EQ(runtime.scheduled_stream_count, 2);
            EXPECT_EQ(runtime.scheduled_prefill_token_size_with_cache, 5);
            EXPECT_EQ(runtime.scheduled_prefill_max_seq_len_with_cache, 3);
            EXPECT_EQ(runtime.admitted_prefill_token_size_without_cache, 5);
            for (const auto& stream : scheduled->streams) {
                EXPECT_EQ(stream->getSPOutputBuffer(), nullptr);
                EXPECT_TRUE(stream->getProposeToken().empty());
            }
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, MtpAdmissionRejectsBeforePlanAndSchedulerReclaimsRequest) {
    auto params                                                       = makeMtpParams(3);
    params.pd_sep_config.role_type                                    = RoleType::PDFUSION;
    params.runtime_config.max_generate_batch_size                     = 8;
    params.runtime_config.fifo_scheduler_config.max_batch_tokens_size = 32;
    auto cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(cache_manager->init());
    const auto      free_blocks = cache_manager->freeBlocksNum();
    PPExecutor      executor(params, cache_manager, false);
    PPScheduler     scheduler(params.runtime_config,
                          params.model_config_,
                          params.pd_sep_config,
                          params.parallelism_config,
                          params.model_specific_config,
                          params.sp_config,
                          cache_manager);
    ResourceContext context;
    context.cache_manager                     = cache_manager;
    auto stream                               = makeStream(context, params.model_config_, 101, {1, 2}, 0);
    stream->generate_status_->status          = StreamState::WAITING;
    auto processor                            = std::make_shared<RecordingLogitsProcessor>();
    processor->mtp_supported                  = false;
    stream->sampling_state_.logits_processors = {processor};
    const auto expected_error = LogitsProcessorFactory::validateMtpCompatibility(stream->getAllLogitsProcessorPtr());
    ASSERT_TRUE(expected_error.has_value());
    ASSERT_TRUE(scheduler.enqueue(stream).ok());
    auto scheduled = scheduler.schedule();
    ASSERT_TRUE(scheduled.ok());
    ASSERT_EQ(scheduled->streams.size(), 1);
    ASSERT_TRUE(stream->isPPInflight());
    EXPECT_LT(cache_manager->freeBlocksNum(), free_blocks);

    auto  transport          = std::make_unique<InMemoryPPTransport>();
    auto* recorded_transport = transport.get();
    executor.transport_      = std::move(transport);
    // All requests are rejected, so process must send an empty plan without invoking a model.
    ASSERT_TRUE(executor.process(scheduled.value()).ok());
    EXPECT_FALSE(stream->isPPInflight());
    EXPECT_EQ(stream->statusInfo().code(), expected_error->code());
    EXPECT_EQ(stream->statusInfo().ToString(), expected_error->ToString());
    ASSERT_EQ(recorded_transport->sent_tensors.size(), 2);
    const auto plan = pp_serialization::deserializePlan(recorded_transport->sent_tensors[1]);
    EXPECT_TRUE(plan.model_input.skip_run);

    auto retired = scheduler.schedule();
    ASSERT_TRUE(retired.ok());
    EXPECT_TRUE(retired->streams.empty());
    EXPECT_EQ(retired->finished_request_ids, (std::vector<int64_t>{101}));
    EXPECT_TRUE(stream->isFinished());
    EXPECT_TRUE(scheduler.empty());
    EXPECT_EQ(cache_manager->freeBlocksNum(), free_blocks);
}

TEST_F(PPBatchStreamProcessorTest, RequestErrorsDoNotRequireSuccessfulTokenPayloads) {
    for (bool mtp_enabled : {false, true}) {
        SCOPED_TRACE(mtp_enabled);
        auto params = makeMtpParams(3);
        if (!mtp_enabled) {
            params.sp_config.type = SP_TYPE_NONE;
        }
        PPExecutor      executor(params, nullptr, true);
        const ErrorInfo error(ErrorCode::INVALID_PARAMS, "initialization failed");
        auto            stream = makeStream(ResourceContext{}, params.model_config_, 101, {1, 2}, 0);
        stream->generateConfig()->return_hidden_states = true;
        PPExecutionResult result;
        result.request_ids = torch::tensor({101}, torch::kInt64);
        if (mtp_enabled) {
            result.new_token_lengths = intTensor({0});
        }
        result.prompt_logits.resize(1);
        result.request_errors = {error};
        result = pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
        ASSERT_EQ(result.request_errors.size(), 1);
        EXPECT_EQ(result.request_errors[0].code(), error.code());
        EXPECT_EQ(result.request_errors[0].ToString(), error.ToString());
        EXPECT_FALSE(result.new_token_ids.defined());
        EXPECT_FALSE(result.propose_token_ids.defined());
        stream->setPPInflight();
        ASSERT_TRUE(executor.batch_stream_processor_->dispatchExecutionResult(StreamGroups({stream}), result).ok());
        EXPECT_FALSE(stream->isPPInflight());
        EXPECT_EQ(stream->statusInfo().code(), error.code());
        EXPECT_EQ(stream->statusInfo().ToString(), error.ToString());
        EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2}));
    }
}

TEST_F(PPBatchStreamProcessorTest, RequestErrorsAndCancellationReachSchedulerAndTailCleanup) {
    for (bool mtp_enabled : {false, true}) {
        SCOPED_TRACE(mtp_enabled);
        for (const std::string stage : {"result", "cancel", "timeout"}) {
            SCOPED_TRACE(stage);
            auto params = makeMtpParams(3);
            if (!mtp_enabled) {
                params.sp_config.type = SP_TYPE_NONE;
            }
            params.pd_sep_config.role_type                                    = RoleType::PDFUSION;
            params.runtime_config.max_generate_batch_size                     = 8;
            params.runtime_config.fifo_scheduler_config.max_batch_tokens_size = 32;
            auto cache_manager =
                std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
            ASSERT_TRUE(cache_manager->init());
            const auto free_blocks = cache_manager->freeBlocksNum();
            PPExecutor head(params, cache_manager, true);
            auto       tail_params                    = params;
            tail_params.parallelism_config.pp_rank    = 1;
            tail_params.parallelism_config.world_rank = 1;
            tail_params.parallelism_config.world_size = 2;
            PPExecutor      tail(tail_params, cache_manager, false);
            PPScheduler     scheduler(params.runtime_config,
                                  params.model_config_,
                                  params.pd_sep_config,
                                  params.parallelism_config,
                                  params.model_specific_config,
                                  params.sp_config,
                                  cache_manager);
            ResourceContext context;
            context.cache_manager = cache_manager;
            auto failed           = makeStream(context, params.model_config_, 101, {1, 2}, 0);
            auto healthy          = makeStream(context, params.model_config_, 202, {3, 4}, 0);
            for (const auto& stream : {failed, healthy}) {
                stream->generate_status_->status = StreamState::WAITING;
                ASSERT_TRUE(scheduler.enqueue(stream).ok());
            }
            auto scheduled = scheduler.schedule();
            ASSERT_TRUE(scheduled.ok());
            ASSERT_EQ(scheduled->streams.size(), 2);
            head.prepareStreams(scheduled->streams);
            ASSERT_EQ(scheduled->streams.size(), 2);
            EXPECT_TRUE(failed->isPPInflight());
            EXPECT_TRUE(healthy->isPPInflight());

            PPExecutionResult result;
            result.request_ids   = torch::tensor({101, 202}, torch::kInt64);
            result.new_token_ids = intTensor({10, 11}).reshape({2, 1});
            if (mtp_enabled) {
                result.new_token_lengths = intTensor({1, 1});
                result.propose_token_ids = intTensor({20, 21, 22, 30, 31, 32}).reshape({2, 3});
            }
            result.prompt_logits.resize(2);
            result.request_errors.resize(2);
            ErrorInfo expected_error(ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN, "request processor failed");
            if (stage == "result") {
                result.request_errors[0] = expected_error;
            } else {
                expected_error = ErrorInfo(stage == "cancel" ? ErrorCode::CANCELLED : ErrorCode::GENERATE_TIMEOUT,
                                           "request ended while in flight");
                failed->reportError(expected_error.code(), expected_error.ToString());
                result.request_errors[0] = ErrorInfo(ErrorCode::UNKNOWN_ERROR, "late processor error");
            }
            // A pending cancellation/timeout must not release KV before the result returns.
            const auto allocated_free_blocks = cache_manager->freeBlocksNum();
            auto       in_flight             = scheduler.schedule();
            ASSERT_TRUE(in_flight.ok());
            EXPECT_TRUE(in_flight->streams.empty());
            EXPECT_TRUE(in_flight->finished_request_ids.empty());
            EXPECT_EQ(cache_manager->freeBlocksNum(), allocated_free_blocks);

            result = pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
            ASSERT_TRUE(
                head.batch_stream_processor_->dispatchExecutionResult(StreamGroups(scheduled->streams), result).ok());
            EXPECT_FALSE(failed->isPPInflight());
            EXPECT_FALSE(healthy->isPPInflight());
            EXPECT_EQ(failed->statusInfo().code(), expected_error.code());
            EXPECT_EQ(failed->completeTokenIdsVec(0), (std::vector<int>{1, 2}));
            EXPECT_FALSE(healthy->hasError());
            EXPECT_EQ(healthy->completeTokenIdsVec(0), (std::vector<int>{3, 4, 11}));
            auto output = failed->nextOutput();
            ASSERT_FALSE(output.ok());
            EXPECT_EQ(output.status().code(), expected_error.code());
            EXPECT_EQ(output.status().ToString(), expected_error.ToString());

            auto retired = scheduler.schedule();
            ASSERT_TRUE(retired.ok());
            EXPECT_EQ(retired->finished_request_ids, (std::vector<int64_t>{101}));
            ASSERT_EQ(retired->streams.size(), 1);
            EXPECT_EQ(retired->streams.front(), healthy);
            EXPECT_TRUE(failed->isFinished());
            EXPECT_EQ(cache_manager->freeBlocksNum(), free_blocks - healthy->curBlocksNum());

            tail.sampling_states_[101] = SamplingState{};
            tail.sampling_states_[202] = SamplingState{};
            auto cleanup               = head.buildPlan(StreamGroups{}, retired->finished_request_ids);
            ASSERT_TRUE(cleanup.ok());
            const auto payload          = pp_serialization::serializePlan(cleanup.value(), false);
            auto       transport        = std::make_unique<InMemoryPPTransport>();
            transport->received_tensors = {torch::tensor({payload.numel()}, torch::kInt64), payload};
            tail.transport_             = std::move(transport);
            ASSERT_TRUE(tail.process(ScheduleOutput{}).ok());
            EXPECT_EQ(tail.sampling_states_.count(101), 0);
            EXPECT_EQ(tail.sampling_states_.count(202), 1);

            healthy->reportError(ErrorCode::CANCELLED, "test cleanup");
            healthy->clearPPInflight();
            ASSERT_TRUE(scheduler.schedule().ok());
            EXPECT_TRUE(scheduler.empty());
            EXPECT_EQ(cache_manager->freeBlocksNum(), free_blocks);
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, EosAndStopKeepSharedStreamTerminationSemantics) {
    for (bool use_stop_words : {false, true}) {
        auto params                                      = makeMtpParams(3);
        params.model_config_.special_tokens.eos_token_id = 10;
        PPExecutor      executor(params, nullptr, true);
        ResourceContext context;
        context.cache_manager =
            std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
        ASSERT_TRUE(context.cache_manager->init());
        auto                         pp        = makeStream(context, params.model_config_, 101, {1, 2}, 0);
        auto                         reference = makeStream(context, params.model_config_, 202, {1, 2}, 0);
        std::list<GenerateStreamPtr> streams_to_prepare{pp, reference};
        executor.prepareStreams(streams_to_prepare);
        for (const auto& stream : {pp, reference}) {
            stream->fakeInitKVBlock(4);
            stream->setIsContextStream(false);
            stream->generateConfig()->max_new_tokens = 16;
            stream->generateConfig()->ignore_eos     = use_stop_words;
            if (use_stop_words) {
                stream->generateConfig()->stop_words_list = {{9, 10}};
            }
        }
        PPExecutionResult result;
        result.request_ids       = torch::tensor({101}, torch::kInt64);
        result.new_token_ids     = intTensor({9, 10, 11, 12}).reshape({1, 4});
        result.new_token_lengths = intTensor({4});
        result.propose_token_ids = intTensor({20, 21, 22}).reshape({1, 3});
        result.request_errors.resize(1);
        result.prompt_logits.resize(1);
        pp->setPPInflight();
        ASSERT_TRUE(executor.batch_stream_processor_->dispatchExecutionResult(StreamGroups({pp}), result).ok());
        reference->specUpdate({result.new_token_ids, 4, result.propose_token_ids[0], {}, {}, {}, true, false, {}});
        EXPECT_EQ(pp->completeTokenIdsVec(0), reference->completeTokenIdsVec(0));
        EXPECT_TRUE(pp->hasEvent(StreamEvents::GenerateDone));
        EXPECT_TRUE(reference->hasEvent(StreamEvents::GenerateDone));
        EXPECT_FALSE(pp->isPPInflight());
    }
}

TEST_F(PPBatchStreamProcessorTest, FakeStreamsBuildPlansWithoutLocalProposeParams) {
    for (const auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION, RoleType::DECODE}) {
            SCOPED_TRACE("type=" + std::to_string(type) + ", role=" + std::to_string(role));
            auto params                              = makeMtpParams(3);
            params.sp_config.type                    = type;
            params.sp_config.sp_dspark_mask_token_id = 63;
            params.pd_sep_config.role_type           = role;
            // The first stage has no local draft model or proposer parameters.
            auto cache_manager =
                std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
            ASSERT_TRUE(cache_manager->init());
            PPExecutor      executor(params, cache_manager, true);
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
            auto plan_status = executor.buildPlan(StreamGroups(streams), {});
            ASSERT_TRUE(plan_status.ok()) << plan_status.status().ToString();
            const auto plan =
                pp_serialization::deserializePlan(pp_serialization::serializePlan(plan_status.value(), false));
            EXPECT_TRUE(plan.model_input.is_fake_stream);
            EXPECT_FALSE(plan.model_input.skip_run);
            EXPECT_EQ(plan.is_decode, decode);
            EXPECT_EQ(plan.model_input.is_target_verify, decode && type != SP_TYPE_NONE);
            const int64_t token_count = decode && type != SP_TYPE_NONE ? 4 : 1;
            EXPECT_EQ(plan.model_input.combo_tokens.numel(), token_count);

            // A fake target result must be usable by the draft chain without
            // logits or per-request sampling state, including on the last stage.
            PPExecutionResult result;
            executor.sampleTokens(plan, GptModelOutputs{}, result);
            EXPECT_TRUE(executor.sampling_states_.empty());
            if (type != SP_TYPE_NONE) {
                EXPECT_EQ(result.new_token_ids.sizes().vec(), (std::vector<int64_t>{1, token_count}));
                EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths),
                          (std::vector<int32_t>{int32_t(token_count)}));
                ASSERT_NE(stream->getSPOutputBuffer(), nullptr);
                EXPECT_EQ(stream->getSPOutputBuffer()->tokens.sizes().vec(), (std::vector<int64_t>{1, 4}));
                EXPECT_FALSE(stream->getSPOutputBuffer()->all_probs.defined());
                EXPECT_FALSE(stream->getSPOutputBuffer()->hidden_states.defined());
            }
            EXPECT_EQ(stream->completeTokenIdsVec(0), history);
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, FakeExecutionResultIsReceivedBeforeDiscarding) {
    auto            params = makeMtpParams(3);
    PPExecutor      executor(params, nullptr, true);
    ResourceContext resources;
    auto            stream =
        PPExecutor::createMinFakeDecodeStream(params.model_config_, params.runtime_config, resources, params.sp_config);
    const auto                history = stream->completeTokenIdsVec(0);
    PPExecutor::InflightBatch batch;
    batch.stream_groups = StreamGroups({stream});

    // The empty fake result cannot be dispatched as a real request result.
    // A second result detects a receive skipped before the fake early return.
    PPExecutionResult fake_result;
    PPExecutionResult next_result;
    next_result.request_ids   = torch::tensor({101}, torch::kInt64);
    next_result.new_token_ids = intTensor({7}).reshape({1, 1});
    auto  transport           = std::make_unique<InMemoryPPTransport>();
    auto* recorded_transport  = transport.get();
    for (const auto& result : {fake_result, next_result}) {
        const auto object = pp_serialization::serializeExecutionResult(result);
        transport->received_tensors.push_back(torch::tensor({object.numel()}, torch::kInt64));
        transport->received_tensors.push_back(object);
    }
    executor.transport_ = std::move(transport);

    ASSERT_TRUE(executor.processExecutionResult(batch).ok());
    EXPECT_EQ(recorded_transport->receive_index, 2);
    EXPECT_EQ(stream->completeTokenIdsVec(0), history);
    const auto received = pp_serialization::deserializeExecutionResult(executor.receiveObject());
    EXPECT_EQ(tensorToVector<int64_t>(received.request_ids), (std::vector<int64_t>{101}));
    EXPECT_EQ(tensorToVector<int32_t>(received.new_token_ids), (std::vector<int32_t>{7}));
    EXPECT_EQ(recorded_transport->receive_index, 4);
}

TEST_F(PPBatchStreamProcessorTest, MtpPreparePreservesPreparedProposalsAndExpandsFakeTokens) {
    auto            params = makeMtpParams(3);
    PPExecutor      executor(params, nullptr, true);
    ResourceContext resource_context;
    auto            stream = makeStream(resource_context, params.model_config_, 101, {1, 2}, 0);
    stream->setIsContextStream(false);
    auto sp_output_buffer           = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer->propose_step  = 3;
    sp_output_buffer->tokens        = intTensor({10, 11, 12, 13}).reshape({1, 4});
    sp_output_buffer->hidden_states = torch::ones({1, 2});
    stream->setSPOutputBuffer(sp_output_buffer);

    auto fake_stream = makeStream(resource_context, params.model_config_, 102, {1, 2}, 0);
    fake_stream->setIsContextStream(false);
    fake_stream->setIsFakeStream(true);
    auto fake_output_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
    fake_output_buffer->tokens = torch::zeros({1, 2}, torch::kInt32);
    fake_stream->setSPOutputBuffer(fake_output_buffer);

    std::list<GenerateStreamPtr> streams_to_prepare{stream, fake_stream};
    executor.prepareStreams(streams_to_prepare);
    executor.prepareStreams(streams_to_prepare);
    EXPECT_EQ(stream->getSPOutputBuffer(), sp_output_buffer);
    EXPECT_EQ(tensorToVector<int32_t>(sp_output_buffer->tokens), (std::vector<int32_t>{10, 11, 12, 13}));
    EXPECT_TRUE(torch::equal(sp_output_buffer->hidden_states, torch::ones({1, 2})));
    EXPECT_EQ(fake_stream->getSPOutputBuffer(), fake_output_buffer);
    EXPECT_EQ(fake_output_buffer->propose_step, 3);
    EXPECT_EQ(fake_output_buffer->tokens.sizes().vec(), (std::vector<int64_t>{1, 4}));
}

TEST_F(PPBatchStreamProcessorTest, MtpPrepareRejectsMissingOrIncompleteDecodeProposals) {
    auto            params = makeMtpParams(3);
    PPExecutor      executor(params, nullptr, true);
    ResourceContext resource_context;
    auto            stream = makeStream(resource_context, params.model_config_, 101, {1, 2}, 0);
    stream->setIsContextStream(false);
    std::list<GenerateStreamPtr> streams_to_prepare{stream};
    EXPECT_THROW(executor.prepareStreams(streams_to_prepare), std::runtime_error);
    EXPECT_EQ(stream->getSPOutputBuffer(), nullptr);

    auto sp_output_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer->tokens = intTensor({10, 11}).reshape({1, 2});
    stream->setSPOutputBuffer(sp_output_buffer);
    EXPECT_THROW(executor.prepareStreams(streams_to_prepare), std::runtime_error);
    EXPECT_EQ(tensorToVector<int32_t>(sp_output_buffer->tokens), (std::vector<int32_t>{10, 11}));
}

TEST_F(PPBatchStreamProcessorTest, MtpPrefillFinishesAtReservedMaxLength) {
    auto            params = makeMtpParams(3);
    PPExecutor      executor(params, nullptr, true);
    ResourceContext resource_context;
    const int       input_length = params.model_config_.max_seq_len - 4;
    auto stream = makeStream(resource_context, params.model_config_, 101, std::vector<int32_t>(input_length, 1), 0);
    stream->generateConfig()->max_new_tokens = 32;
    stream->setReserveStep(4);
    std::list<GenerateStreamPtr> streams_to_prepare{stream};
    executor.prepareStreams(streams_to_prepare);
    const auto sp_output_buffer = stream->getSPOutputBuffer();
    EXPECT_EQ(stream->maxTokenNum(), input_length + 1);

    PPExecutionResult result;
    result.request_ids       = torch::tensor({101}, torch::kInt64);
    result.new_token_ids     = intTensor({10}).reshape({1, 1});
    result.new_token_lengths = intTensor({1});
    result.propose_token_ids = intTensor({11, 12, 13}).reshape({1, 3});
    result.prompt_logits.resize(1);
    result.request_errors.resize(1);
    stream->setPPInflight();

    ASSERT_TRUE(executor.batch_stream_processor_->dispatchExecutionResult(StreamGroups({stream}), result).ok());
    EXPECT_FALSE(stream->hasError());
    EXPECT_EQ(stream->seqLength(), input_length + 1);
    EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
    EXPECT_FALSE(stream->isPPInflight());
    EXPECT_EQ(stream->getSPOutputBuffer(), sp_output_buffer);
}

TEST_F(PPBatchStreamProcessorTest, MtpCancelledOrFinishedUpdatePreservesProposalBuffer) {
    for (bool cancelled : {false, true}) {
        SCOPED_TRACE(cancelled);
        auto                         params = makeMtpParams(3);
        PPExecutor                   executor(params, nullptr, true);
        ResourceContext              resource_context;
        auto                         stream = makeStream(resource_context, params.model_config_, 101, {1, 2}, 0);
        std::list<GenerateStreamPtr> streams_to_prepare{stream};
        executor.prepareStreams(streams_to_prepare);
        const auto sp_output_buffer = stream->getSPOutputBuffer();
        sp_output_buffer->tokens.copy_(intTensor({10, 11, 12, 13}).reshape({1, 4}));
        stream->setProposeToken({10, 11, 12, 13});

        PPExecutionResult result;
        result.request_ids       = torch::tensor({101}, torch::kInt64);
        result.new_token_ids     = intTensor({20}).reshape({1, 1});
        result.new_token_lengths = intTensor({1});
        result.propose_token_ids = intTensor({21, 22, 23}).reshape({1, 3});
        result.prompt_logits.resize(1);
        result.request_errors.resize(1);
        stream->setPPInflight();
        if (cancelled) {
            stream->reportError(ErrorCode::CANCELLED, "cancelled");
        } else {
            stream->generate_status_->status = StreamState::FINISHED;
        }

        ASSERT_TRUE(executor.batch_stream_processor_->dispatchExecutionResult(StreamGroups({stream}), result).ok());
        EXPECT_EQ(stream->hasError(), cancelled);
        EXPECT_FALSE(stream->isPPInflight());
        EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2}));
        EXPECT_EQ(stream->getSPOutputBuffer(), sp_output_buffer);
        EXPECT_EQ(tensorToVector<int32_t>(sp_output_buffer->tokens), (std::vector<int32_t>{10, 11, 12, 13}));
        EXPECT_EQ(stream->getProposeToken(), (std::vector<int>{10, 11, 12, 13}));
    }
}

TEST_F(PPBatchStreamProcessorTest, TailExecutionFeedsNextHeadPlanAcrossRounds) {
    for (const auto& [count, type] : std::vector<std::pair<int32_t, SpeculativeType>>{{1, SP_TYPE_MTP},
                                                                                      {3, SP_TYPE_MTP},
                                                                                      {4, SP_TYPE_MTP},
                                                                                      {1, SP_TYPE_EAGLE},
                                                                                      {3, SP_TYPE_EAGLE},
                                                                                      {4, SP_TYPE_EAGLE},
                                                                                      {1, SP_TYPE_DSPARK},
                                                                                      {3, SP_TYPE_DSPARK},
                                                                                      {4, SP_TYPE_DSPARK}}) {
        for (const auto& [pd_bootstrap, first_accept_len] :
             std::vector<std::pair<bool, int32_t>>{{false, 1}, {true, 1}, {true, 2}}) {
            /** DSpARK has no incoming d1 to accept. */
            if (type == SP_TYPE_DSPARK && first_accept_len == 2) {
                continue;
            }
            SCOPED_TRACE("K=" + std::to_string(count) + ", type=" + std::to_string(type) + ", PD="
                         + std::to_string(pd_bootstrap) + ", first_accept_len=" + std::to_string(first_accept_len));
            auto params                                      = makeMtpParams(count);
            params.sp_config.type                            = type;
            params.sp_config.sp_dspark_mask_token_id         = 63;
            params.model_config_.special_tokens.eos_token_id = -1;
            params.pd_sep_config.role_type                   = pd_bootstrap ? RoleType::DECODE : RoleType::PDFUSION;
            auto cache =
                std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
            ASSERT_TRUE(cache->init());
            PPExecutor head(params, cache, true);
            auto       tail_params                    = params;
            tail_params.parallelism_config.pp_rank    = 1;
            tail_params.parallelism_config.world_rank = 1;
            tail_params.parallelism_config.world_size = 2;
            auto       propose_params                 = makeMtpProposeParams(tail_params);
            PPExecutor tail(tail_params, nullptr, false, MlaOpsType::AUTO, nullptr, nullptr, propose_params.get());
            auto       target       = std::make_unique<RecordingDraftModel>();
            auto*      target_model = target.get();
            tail.setModel(std::move(target));
            std::vector<GptModelInputs>* draft_inputs = nullptr;
            RecordingDSparkModel*        dspark_model = nullptr;
            if (type == SP_TYPE_DSPARK) {
                auto draft        = std::make_unique<RecordingDSparkModel>(count, 10);
                dspark_model      = draft.get();
                draft_inputs      = &draft->inputs;
                tail.draft_model_ = std::move(draft);
            } else {
                auto draft        = std::make_unique<RecordingDraftModel>();
                draft_inputs      = &draft->inputs;
                tail.draft_model_ = std::move(draft);
            }
            const int32_t vocab_offset = type == SP_TYPE_EAGLE ? 17 : 0;
            if (vocab_offset) {
                const auto d2t_map =
                    (torch::arange(64, torch::TensorOptions(torch::kLong).device(torch::kCUDA)) + vocab_offset)
                        .remainder(64);
                tail.fast_topk_sampler_   = std::make_unique<speculative::FastTopKSampler>(d2t_map);
                tail.speculative_sampler_ = std::make_unique<speculative::SpeculativeSampler>(d2t_map, count);
            }
            auto  transport = std::make_unique<InMemoryPPTransport>();
            auto* wire      = transport.get();
            tail.transport_ = std::move(transport);
            ResourceContext resources;
            resources.cache_manager = cache;
            resources.role_type     = params.pd_sep_config.role_type;
            std::vector<std::vector<int32_t>> history{{1, 2}, {3, 4, 5}};
            std::vector<GenerateStreamPtr>    streams;
            for (int row = 0; row < 2; ++row) {
                auto stream = makeStream(resources, params.model_config_, 101 + row, history[row], 0);
                stream->generateConfig()->do_sample      = false;
                stream->generateConfig()->max_new_tokens = 20;
                stream->fakeInitKVBlock(4);
                streams.push_back(stream);
            }
            std::list<GenerateStreamPtr> batch(streams.begin(), streams.end());
            head.prepareStreams(batch);
            if (pd_bootstrap) {
                /** Post-admission state: a new handoff and a running request with full proposals. */
                for (int row = 0; row < 2; ++row) {
                    const int32_t anchor = 20 + row * 10;
                    if (row == 1) {
                        streams[row]->update({intTensor({29}).reshape({1, 1}), 1});
                        history[row].push_back(29);
                    }
                    streams[row]->update({intTensor({anchor}).reshape({1, 1}), 1});
                    streams[row]->initSpeculativeHandoffPositions();
                    history[row].push_back(anchor);
                    std::vector<int32_t> proposals(count + 1, 0);
                    proposals[0] = anchor;
                    if (type != SP_TYPE_DSPARK || row == 1) {
                        proposals[1] = 10 + row + vocab_offset;
                    }
                    if (row == 1) {
                        for (int32_t step = 1; step < count; ++step) {
                            proposals[step + 1] = 11 + 2 * step + vocab_offset;
                        }
                    }
                    streams[row]->getSPOutputBuffer()->tokens.copy_(intTensor(proposals).reshape({1, count + 1}));
                    streams[row]->setProposeToken(proposals);
                    streams[row]->setContainProposeToken(true);
                }
                const auto steady_plan = head.batch_stream_processor_->gatherSamplingPlan(StreamGroups({streams[1]}));
                auto       init_result = makeInitializedResult(steady_plan);
                tail.batch_stream_processor_->initSamplingStates(steady_plan, tail.sampling_states_, init_result);
                ASSERT_FALSE(init_result.request_errors[0].hasError());
                EXPECT_EQ(tail.sampling_states_.count(101), 0);
            }

            for (int round = pd_bootstrap ? 1 : 0; round < 3; ++round) {
                SCOPED_TRACE(round);
                for (const auto& stream : streams) {
                    stream->generateConfig()->return_all_hidden_states = round == 0 && count == 1;
                    stream->setReturnLastHiddenStates(round == 0 && count == 1);
                }
                head.prepareStreams(batch);
                auto plan_status = head.buildPlan(StreamGroups(batch), {});
                ASSERT_TRUE(plan_status.ok()) << plan_status.status().ToString();
                const auto& plan = plan_status.value();
                EXPECT_EQ(plan.is_decode, round != 0);
                EXPECT_EQ(plan.model_input.is_target_verify, round != 0);
                EXPECT_EQ(plan.model_input.need_all_hidden_states, round == 0 && count == 1);
                EXPECT_FALSE(plan.output_config.return_all_hidden_states);
                if (round != 0) {
                    EXPECT_TRUE(torch::equal(plan.model_input.lm_output_indexes.cpu(),
                                             torch::arange(2 * (count + 1), torch::kInt32)));
                }
                std::vector<int32_t> lengths{1, 1};
                if (round == 1) {
                    lengths = {first_accept_len, count + 1};
                } else if (round == 2) {
                    lengths = {count + 1, std::min(3, count + 1)};
                }
                std::vector<std::vector<int32_t>> committed(2);
                target_model->next_tokens.clear();
                for (int row = 0; row < 2; ++row) {
                    if (round == 0) {
                        committed[row] = {20 + row * 10};
                        target_model->next_tokens.push_back(committed[row][0]);
                    } else {
                        const auto previous = streams[row]->getProposeToken();
                        const auto verify_tokens =
                            plan.model_input.combo_tokens.narrow(0, row * (count + 1), count + 1);
                        EXPECT_EQ(tensorToVector<int32_t>(verify_tokens), previous);
                        EXPECT_EQ(plan.model_input.prefix_lengths[row].item<int32_t>(), history[row].size() - 1);
                        EXPECT_EQ(plan.model_input.input_lengths[row].item<int32_t>(), count + 1);
                        committed[row].assign(previous.begin() + 1, previous.begin() + lengths[row]);
                        committed[row].push_back(40 + round * 2 + row);
                        auto target_tokens = std::vector<int32_t>(previous.begin() + 1, previous.end());
                        target_tokens.push_back(committed[row].back());
                        target_tokens[lengths[row] - 1] = committed[row].back();
                        target_model->next_tokens.insert(
                            target_model->next_tokens.end(), target_tokens.begin(), target_tokens.end());
                    }
                }
                for (const auto& object : {pp_serialization::serializePlan(plan, false),
                                           pp_serialization::serializeTensorsMetadata(PPIntermediateTensors{})}) {
                    wire->received_tensors.push_back(torch::tensor({object.numel()}, torch::kInt64));
                    wire->received_tensors.push_back(object);
                }
                const auto sends_before        = wire->sent_tensors.size();
                const auto draft_before        = draft_inputs->size();
                const auto hidden_reads_before = target_model->hidden_requests.size();
                if (dspark_model) {
                    dspark_model->first_token_ = 10 + round * 4;
                }
                ASSERT_TRUE(tail.process(ScheduleOutput{}).ok());
                ASSERT_EQ(wire->sent_tensors.size(), sends_before + 2);
                const auto result = pp_serialization::deserializeExecutionResult(wire->sent_tensors.back());
                ASSERT_EQ(target_model->hidden_requests.size(), hidden_reads_before + 1);
                EXPECT_EQ(target_model->hidden_requests.back(), plan.model_input.combo_tokens.numel());
                EXPECT_FALSE(result.all_hidden_states.defined());
                EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), lengths);
                ASSERT_EQ(draft_inputs->size(), draft_before + (dspark_model ? 2 : count));
                EXPECT_EQ(result.propose_token_ids.sizes().vec(), (std::vector<int64_t>{2, count}));
                if (dspark_model) {
                    const auto& commit = draft_inputs->at(draft_before);
                    EXPECT_EQ(commit.dspark_call_phase, DSparkCallPhase::COMMIT);
                    EXPECT_TRUE(torch::equal(commit.combo_tokens, plan.model_input.combo_tokens));
                    EXPECT_TRUE(torch::equal(commit.input_lengths, plan.model_input.input_lengths));
                    EXPECT_TRUE(torch::equal(commit.prefix_lengths, plan.model_input.prefix_lengths));
                    EXPECT_TRUE(
                        torch::equal(commit.last_hidden_states,
                                     target_model->getMtpTargetHiddenStates(plan.model_input.combo_tokens.numel())));
                    const auto& propose = draft_inputs->at(draft_before + 1);
                    EXPECT_EQ(propose.dspark_call_phase, DSparkCallPhase::PROPOSE);
                    const auto expected_prefix =
                        plan.model_input.prefix_lengths.cpu()
                        + (round == 0 ? plan.model_input.input_lengths.cpu() : intTensor(lengths));
                    EXPECT_TRUE(torch::equal(propose.prefix_lengths.cpu(), expected_prefix));
                    auto expected_query = torch::full({2, count}, 63, torch::kInt32);
                    for (int row = 0; row < 2; ++row) {
                        expected_query[row][0] = committed[row].back();
                    }
                    EXPECT_TRUE(torch::equal(propose.combo_tokens.cpu(), expected_query.flatten()));
                } else if (round != 0) {
                    const auto& update          = draft_inputs->at(draft_before);
                    auto        expected_tokens = committed[0];
                    expected_tokens.insert(expected_tokens.end(), committed[1].begin(), committed[1].end());
                    EXPECT_EQ(tensorToVector<int32_t>(update.combo_tokens), expected_tokens);
                    EXPECT_EQ(tensorToVector<int32_t>(update.input_lengths), lengths);
                    std::vector<int32_t> hidden_rows;
                    for (int row = 0; row < 2; ++row) {
                        for (int32_t offset = 0; offset < lengths[row]; ++offset) {
                            hidden_rows.push_back(row * (count + 1) + offset);
                        }
                    }
                    const auto expected_hidden = target_model->hidden_buffer.index_select(
                        0, intTensor(hidden_rows).to(torch::kCUDA, torch::kLong));
                    EXPECT_TRUE(torch::equal(update.last_hidden_states, expected_hidden));
                    for (int32_t step = 1; step < count; ++step) {
                        EXPECT_TRUE(
                            torch::equal(draft_inputs->at(draft_before + step).sequence_lengths.cpu(),
                                         plan.model_input.prefix_lengths.cpu() + intTensor(lengths) + step - 1));
                    }
                }
                for (int row = 0; row < 2; ++row) {
                    ASSERT_FALSE(result.request_errors[row].hasError()) << result.request_errors[row].ToString();
                    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_ids[row].narrow(0, 0, lengths[row])),
                              committed[row]);
                    streams[row]->setPPInflight();
                }
                ASSERT_TRUE(head.batch_stream_processor_->dispatchExecutionResult(StreamGroups(batch), result).ok());
                for (int row = 0; row < 2; ++row) {
                    history[row].insert(history[row].end(), committed[row].begin(), committed[row].end());
                    EXPECT_EQ(streams[row]->completeTokenIdsVec(0), history[row]);
                    EXPECT_FALSE(streams[row]->isPPInflight());
                    std::vector<int32_t> expected_proposals{committed[row].back()};
                    for (int32_t step = 0; step < count; ++step) {
                        expected_proposals.push_back(dspark_model ?
                                                         dspark_model->first_token_ + row * count + step :
                                                         10 + 2 * (draft_before + step) + row + vocab_offset);
                    }
                    EXPECT_EQ(streams[row]->getProposeToken(), expected_proposals);
                }
            }
            auto cleanup = head.buildPlan(StreamGroups{}, {101, 102});
            ASSERT_TRUE(cleanup.ok());
            const auto payload = pp_serialization::serializePlan(cleanup.value(), false);
            wire->received_tensors.push_back(torch::tensor({payload.numel()}, torch::kInt64));
            wire->received_tensors.push_back(payload);
            const auto calls_before = draft_inputs->size();
            ASSERT_TRUE(tail.process(ScheduleOutput{}).ok());
            EXPECT_TRUE(tail.sampling_states_.empty());
            EXPECT_EQ(draft_inputs->size(), calls_before);
        }
    }
}

TEST_F(PPBatchStreamProcessorTest, ActiveCPRequiresPrefillRoleButImportedCPDoesNot) {
    for (const auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        for (const auto role : {RoleType::PREFILL, RoleType::DECODE, RoleType::PDFUSION}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", role=" << role);
            auto params                                        = makeMtpParams(3);
            params.sp_config.type                              = type;
            params.sp_config.sp_dspark_mask_token_id           = 63;
            params.pd_sep_config.role_type                     = role;
            params.parallelism_config.tp_size                  = 2;
            params.parallelism_config.world_size               = 4;
            params.parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
            if (role == RoleType::PREFILL) {
                EXPECT_NO_THROW({ PPExecutor executor(params, nullptr, true); });
            } else {
                try {
                    PPExecutor executor(params, nullptr, true);
                    FAIL() << "active CP accepted a role that runs verify/decode";
                } catch (const std::runtime_error& error) {
                    EXPECT_NE(std::string(error.what()).find("PP context parallel execution requires the PREFILL role"),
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

TEST_F(PPBatchStreamProcessorTest, NonPositiveSpeculativeWidthIsRejectedAtStartup) {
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

TEST_F(PPBatchStreamProcessorTest, MtpPlanAcceptsDefaultSingleSequenceAndRejectsBeamSearch) {
    ResourceContext  resource_context;
    EngineInitParams params;
    params.model_id                                 = 0;
    params.model_config_                            = makeModelConfig();
    params.model_config_.num_layers                 = 2;
    params.parallelism_config.pp_size               = 2;
    params.parallelism_config.world_size            = 2;
    params.parallelism_config.pp_stage_layer_counts = {1, 1};
    params.sp_config.type                           = SP_TYPE_MTP;
    params.sp_config.gen_num_per_cycle              = 1;
    params.py_model                                 = py::none();
    PPExecutor executor(params, nullptr, /*warm_up=*/true);

    for (int32_t num_return_sequences : {0, 1}) {
        auto stream = makeStream(resource_context, params.model_config_, 101, {1, 2}, num_return_sequences);
        EXPECT_EQ(stream->currentBatchSize(), 1);
        EXPECT_EQ(stream->nextBatchSize(), 1);
        std::list<GenerateStreamPtr> streams_to_prepare{stream};
        executor.prepareStreams(streams_to_prepare);
        auto plan = executor.buildPlan(StreamGroups({stream}), {});
        ASSERT_TRUE(plan.ok()) << plan.status().ToString();
        EXPECT_FALSE(plan->is_decode);
        EXPECT_FALSE(plan->model_input.skip_run);
        EXPECT_EQ(plan->sampling_plan.num_return_sequences, std::vector<int32_t>({num_return_sequences}));
        EXPECT_EQ(plan->sampling_plan.token_ids.size(0), 1);
    }

    auto beam_stream                         = makeStream(resource_context, params.model_config_, 103, {1, 2}, 0);
    beam_stream->generateConfig()->num_beams = 2;
    EXPECT_THROW((void)executor.buildPlan(StreamGroups({beam_stream}), {}), std::runtime_error);
}

TEST_F(PPBatchStreamProcessorTest, DecodePhaseDoesNotDependOnSpeculativeMode) {
    auto params           = makeMtpParams(3);
    params.sp_config.type = SP_TYPE_NONE;
    auto cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(cache_manager->init());
    PPExecutor executor(params, cache_manager, true);

    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;
    auto stream                    = makeStream(resource_context, params.model_config_, 101, {1, 2}, 0);
    stream->fakeInitKVBlock(4);
    stream->setIsContextStream(false);

    auto plan = executor.buildPlan(StreamGroups({stream}), {});
    ASSERT_TRUE(plan.ok()) << plan.status().ToString();
    EXPECT_TRUE(plan->is_decode);
    EXPECT_FALSE(plan->model_input.is_target_verify);
}

TEST_F(PPBatchStreamProcessorTest, PlanSerializationPreservesCacheBlocksToZero) {
    PPExecutionPlan plan;
    plan.model_input.kv_cache_blocks_to_zero = intTensor({3, 5, 8});

    const auto round_trip = pp_serialization::deserializePlan(pp_serialization::serializePlan(plan, false));

    EXPECT_TRUE(torch::equal(round_trip.model_input.kv_cache_blocks_to_zero, plan.model_input.kv_cache_blocks_to_zero));
}

TEST_F(PPBatchStreamProcessorTest, MtpDispatchCommitsAcceptedLinearState) {
    struct Case {
        int                  input_len;
        int                  num_new_tokens;
        int                  max_new_tokens;
        std::vector<int32_t> expected_linear_blocks;
        int                  draft_count = 1;
    };
    const std::vector<Case> cases = {
        {2, 2, 8, {2, 1, 3, 4}},
        {2, 1, 8, {1, 2, 3, 4}},
        {2, 2, 1, {1, 2, 3, 4}},
        {4, 2, 8, {1, 2, 3, 4}},
        {2, 3, 8, {3, 2, 1, 4}, 3},
        {2, 4, 8, {3, 4, 1, 2}, 3},
        {2, 4, 1, {1, 2, 3, 4}, 3},
        {4, 4, 8, {1, 4, 3, 2}, 3},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(::testing::Message() << "input_len=" << c.input_len << " num_new_tokens=" << c.num_new_tokens
                                          << " max_new_tokens=" << c.max_new_tokens);
        auto            cache_config = test::makeSimpleHybridMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16, 1);
        ResourceContext resource_context;
        resource_context.cache_manager = std::make_shared<KVCacheManager>(cache_config);
        const auto model_config        = makeModelConfig();
        auto       stream = makeStream(resource_context, model_config, 101, std::vector<int32_t>(c.input_len, 1), 0);
        stream->generateConfig()->max_new_tokens = c.max_new_tokens;
        auto sp_output_buffer                    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_output_buffer->propose_step           = c.draft_count;
        sp_output_buffer->tokens                 = torch::zeros({1, c.draft_count + 1}, torch::kInt32);
        stream->setSPOutputBuffer(sp_output_buffer);
        stream->setIsContextStream(false);
        stream->fakeInitKVBlock(4);
        auto& resource = stream->kvCacheMutable().cacheResource(0);
        resource.mutableBlockIds("linear").assign(BlockIndicesType{1, 2, 3, 4});
        resource.mutableBlockIds("full1").assign(BlockIndicesType{5, 6, 7, 8});

        PPBatchStreamProcessor processor(
            model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, cache_config, true, SP_TYPE_MTP);
        PPExecutionResult result;
        result.request_ids       = torch::tensor({101}, torch::kInt64);
        result.new_token_ids     = torch::arange(10, 11 + c.draft_count, torch::kInt32).reshape({1, c.draft_count + 1});
        result.new_token_lengths = intTensor({c.num_new_tokens});
        result.propose_token_ids = torch::arange(20, 20 + c.draft_count, torch::kInt32).reshape({1, c.draft_count});
        result.prompt_logits.resize(1);
        result.request_errors.resize(1);
        ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result).ok());
        EXPECT_FALSE(stream->hasError());
        EXPECT_EQ(stream->seqLength(), c.input_len + std::min(c.num_new_tokens, c.max_new_tokens));
        EXPECT_EQ(resource.blocks("linear"), c.expected_linear_blocks);
        EXPECT_EQ(resource.kernelBlocks("linear"), c.expected_linear_blocks);
        EXPECT_EQ(resource.blocks("full1"), BlockIndicesType({5, 6, 7, 8}));
    }
}

TEST_F(PPBatchStreamProcessorTest, MixedReturnSequencesPlanRoundTripAndDispatch) {
    ResourceContext resource_context;
    const auto      model_config = makeModelConfig();

    auto multi_stream                           = makeStream(resource_context, model_config, 101, {1, 2}, 2);
    auto single_stream                          = makeStream(resource_context, model_config, 202, {3, 4, 5}, 1);
    auto multi_config                           = multi_stream->generateConfig();
    multi_config->do_sample                     = true;
    multi_config->top_k                         = 7;
    multi_config->combo_token_size              = 2;
    multi_config->banned_combo_token_ids        = {{20, 21}};
    multi_config->end_think_token_ids           = {30, 31};
    multi_config->enable_cross_sequence_ban     = true;
    multi_config->cross_seq_diverge_start_combo = 3;
    single_stream->generateConfig()->do_sample  = true;
    single_stream->generateConfig()->top_k      = 3;

    std::list<GenerateStreamPtr> streams{multi_stream, single_stream};
    StreamGroups                 stream_groups(streams);
    PDSepConfig                  pd_sep_config;
    ProfilingDebugLoggingConfig  profiling_debug_logging_config;
    CacheConfig                  cache_config;
    PPBatchStreamProcessor processor(model_config, pd_sep_config, profiling_debug_logging_config, cache_config, true);

    PPExecutionPlan plan;
    TensorHolder    holder;
    auto            model_input = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(model_input.ok());
    plan.model_input   = std::move(model_input.value());
    plan.sampling_plan = processor.gatherSamplingPlan(stream_groups);
    plan.output_config = processor.gatherOutputConfig(stream_groups);

    const auto& sampling_plan = plan.sampling_plan;
    EXPECT_EQ(sampling_plan.num_return_sequences, (std::vector<int32_t>{2, 1}));
    EXPECT_EQ(tensorToVector<int64_t>(sampling_plan.request_ids), (std::vector<int64_t>{101, 202}));
    EXPECT_EQ(sampling_plan.token_ids.sizes().vec(), (std::vector<int64_t>{3, 4}));
    EXPECT_EQ(tensorToVector<int32_t>(sampling_plan.token_ids[0].narrow(0, 0, 2)), (std::vector<int32_t>{1, 2}));
    EXPECT_EQ(tensorToVector<int32_t>(sampling_plan.token_ids[1].narrow(0, 0, 2)), (std::vector<int32_t>{1, 2}));
    EXPECT_EQ(tensorToVector<int32_t>(sampling_plan.token_ids[2].narrow(0, 0, 3)), (std::vector<int32_t>{3, 4, 5}));
    EXPECT_EQ(tensorToVector<int32_t>(sampling_plan.top_k), (std::vector<int32_t>{7, 7, 3}));
    ASSERT_EQ(sampling_plan.logits_processor_configs.size(), 2);
    const auto& processor_config = sampling_plan.logits_processor_configs[0];
    EXPECT_EQ(processor_config.combo_token_size, 2);
    EXPECT_EQ(processor_config.banned_combo_token_ids, (std::vector<std::vector<int>>{{20, 21}}));
    EXPECT_EQ(processor_config.end_think_token_ids, (std::vector<int>{30, 31}));
    EXPECT_TRUE(processor_config.enable_cross_sequence_ban);
    EXPECT_EQ(processor_config.cross_seq_diverge_start_combo, 3);

    auto round_trip_plan = pp_serialization::deserializePlan(pp_serialization::serializePlan(plan, false));
    EXPECT_EQ(round_trip_plan.sampling_plan.num_return_sequences, (std::vector<int32_t>{2, 1}));
    EXPECT_EQ(tensorToVector<int64_t>(round_trip_plan.sampling_plan.request_ids), (std::vector<int64_t>{101, 202}));
    ASSERT_EQ(round_trip_plan.sampling_plan.logits_processor_configs.size(), 2);
    EXPECT_TRUE(round_trip_plan.sampling_plan.logits_processor_configs[0].enable_cross_sequence_ban);
    EXPECT_EQ(round_trip_plan.sampling_plan.logits_processor_configs[0].cross_seq_diverge_start_combo, 3);

    GptModelOutputs model_output;
    SamplerOutput   sampler_output;
    sampler_output.token_ids = torch::tensor({10, 11, 12}, torch::kInt32).reshape({3, 1});
    sampler_output.success   = torch::tensor({true, true, true}, torch::kBool);
    auto result              = makeInitializedResult(plan.sampling_plan);
    processor.fillExecutionResult(plan, model_output, sampler_output, result);
    EXPECT_EQ(result.request_errors.size(), 2);

    auto round_trip_result =
        pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
    ASSERT_TRUE(processor.dispatchExecutionResult(stream_groups, round_trip_result).ok());
    EXPECT_EQ(multi_stream->completeTokenIdsVec(0), (std::vector<int>{1, 2, 10}));
    EXPECT_EQ(multi_stream->completeTokenIdsVec(1), (std::vector<int>{1, 2, 11}));
    EXPECT_EQ(single_stream->completeTokenIdsVec(0), (std::vector<int>{3, 4, 5, 12}));
}

TEST_F(PPBatchStreamProcessorTest, PromptLogitsAndHiddenStatesPlanResultRoundTripAndDispatch) {
    ResourceContext resource_context;
    const auto      model_config = makeModelConfig();

    auto prompt_logits_stream                      = makeStream(resource_context, model_config, 301, {1, 2, 3}, 1);
    auto regular_stream                            = makeStream(resource_context, model_config, 302, {4, 5}, 1);
    auto prompt_logits_config                      = prompt_logits_stream->generateConfig();
    prompt_logits_config->max_new_tokens           = 1;
    prompt_logits_config->return_prompt_logits     = true;
    prompt_logits_config->return_hidden_states     = true;
    prompt_logits_config->return_all_hidden_states = true;
    prompt_logits_stream->setReturnLastHiddenStates(true);
    prompt_logits_config->prompt_logits_top_k              = 2;
    prompt_logits_config->prompt_logits_start              = 1;
    prompt_logits_config->prompt_logits_end                = 3;
    prompt_logits_config->return_target_logprob            = true;
    regular_stream->generateConfig()->max_new_tokens       = 1;
    regular_stream->generateConfig()->return_hidden_states = true;

    std::list<GenerateStreamPtr> streams{prompt_logits_stream, regular_stream};
    StreamGroups                 stream_groups(streams);
    PDSepConfig                  pd_sep_config;
    ProfilingDebugLoggingConfig  profiling_debug_logging_config;
    CacheConfig                  cache_config;
    PPBatchStreamProcessor processor(model_config, pd_sep_config, profiling_debug_logging_config, cache_config, true);

    PPExecutionPlan plan;
    TensorHolder    holder;
    auto            model_input = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(model_input.ok());
    plan.model_input   = std::move(model_input.value());
    plan.sampling_plan = processor.gatherSamplingPlan(stream_groups);
    plan.output_config = processor.gatherOutputConfig(stream_groups);

    auto round_trip_plan = pp_serialization::deserializePlan(pp_serialization::serializePlan(plan, false));
    EXPECT_TRUE(round_trip_plan.model_input.need_all_logits);
    EXPECT_TRUE(round_trip_plan.model_input.need_all_hidden_states);
    EXPECT_TRUE(round_trip_plan.output_config.return_all_hidden_states);
    ASSERT_EQ(round_trip_plan.output_config.prompt_logits_requests.size(), 2);
    const auto& prompt_logits_request = round_trip_plan.output_config.prompt_logits_requests[0];
    EXPECT_TRUE(prompt_logits_request.enabled);
    EXPECT_EQ(prompt_logits_request.top_k, 2);
    EXPECT_EQ(prompt_logits_request.start, 1);
    EXPECT_EQ(prompt_logits_request.end, 3);
    EXPECT_TRUE(prompt_logits_request.return_target_logprob);
    EXPECT_FALSE(round_trip_plan.output_config.prompt_logits_requests[1].enabled);

    GptModelOutputs model_output;
    const auto      token_count    = round_trip_plan.model_input.combo_tokens.numel();
    model_output.hidden_states     = torch::tensor({5.0f, 6.0f, 9.0f, 10.0f}).reshape({2, 2});
    model_output.all_hidden_states = torch::arange(token_count * 2, torch::kFloat32).reshape({token_count, 2});
    model_output.all_logits        = torch::arange(token_count * model_config.vocab_size, torch::kFloat32)
                                  .reshape({token_count, static_cast<int64_t>(model_config.vocab_size)});

    SamplerOutput sampler_output;
    sampler_output.token_ids = torch::tensor({10, 11}, torch::kInt32).reshape({2, 1});
    sampler_output.success   = torch::tensor({true, true}, torch::kBool);
    auto result              = makeInitializedResult(round_trip_plan.sampling_plan);
    processor.fillExecutionResult(round_trip_plan, model_output, sampler_output, result);

    auto round_trip_result =
        pp_serialization::deserializeExecutionResult(pp_serialization::serializeExecutionResult(result));
    ASSERT_EQ(round_trip_result.prompt_logits.size(), 2);
    EXPECT_TRUE(torch::equal(round_trip_result.all_hidden_states, model_output.all_hidden_states));
    ASSERT_TRUE(round_trip_result.prompt_logits[0].has_value());
    EXPECT_FALSE(round_trip_result.prompt_logits[1].has_value());
    EXPECT_EQ(round_trip_result.prompt_logits[0]->topk_logprobs.sizes().vec(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(round_trip_result.prompt_logits[0]->target_logprobs.numel(), 1);

    ASSERT_TRUE(processor.dispatchExecutionResult(stream_groups, round_trip_result).ok());
    auto prompt_logits_output = prompt_logits_stream->nextOutput(1000);
    auto regular_output       = regular_stream->nextOutput(1000);
    ASSERT_TRUE(prompt_logits_output.ok());
    ASSERT_TRUE(regular_output.ok());
    ASSERT_EQ(prompt_logits_output.value().generate_outputs.size(), 1);
    ASSERT_EQ(regular_output.value().generate_outputs.size(), 1);
    EXPECT_TRUE(prompt_logits_output.value().generate_outputs[0].prompt_logits.has_value());
    EXPECT_FALSE(regular_output.value().generate_outputs[0].prompt_logits.has_value());
    ASSERT_TRUE(prompt_logits_output.value().generate_outputs[0].hidden_states.has_value());
    ASSERT_TRUE(regular_output.value().generate_outputs[0].hidden_states.has_value());
    EXPECT_EQ(tensorToVector<float>(*prompt_logits_output.value().generate_outputs[0].hidden_states),
              (std::vector<float>{5.0f, 6.0f}));
    EXPECT_EQ(tensorToVector<float>(*regular_output.value().generate_outputs[0].hidden_states),
              (std::vector<float>{9.0f, 10.0f}));
    ASSERT_TRUE(prompt_logits_output.value().generate_outputs[0].all_hidden_states.has_value());
    EXPECT_TRUE(torch::equal(*prompt_logits_output.value().generate_outputs[0].all_hidden_states,
                             model_output.all_hidden_states.narrow(0, 0, 3)));
    EXPECT_FALSE(regular_output.value().generate_outputs[0].all_hidden_states.has_value());
}

// Regression for the official PP request-error refactor + local fastgen merge.
// The stream has already advanced to the FINAL chunk when an older result arrives.
TEST_F(PPBatchStreamProcessorTest, DelayedChunkResultUsesDispatchSnapshot) {
    ResourceContext resources;
    const auto      model_config = makeModelConfig();
    auto            stream       = makeStream(resources, model_config, 901, {1, 2, 3, 4, 5, 6, 7, 8}, 1);
    stream->enable_fast_gen_     = true;
    stream->resetChunkLen(8, 8);
    ASSERT_FALSE(stream->isChunkStream());
    stream->ppChunkDispatched();
    PPBatchStreamProcessor processor(model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, true);
    PPExecutionResult      result;
    result.request_ids   = torch::tensor({901}, torch::kInt64);
    result.new_token_ids = intTensor({12}).reshape({1, 1});
    result.prompt_logits.resize(1);
    result.request_errors.resize(1);
    const std::vector<PPStreamRoundSnapshot> intermediate{{1, 4, true, true}};
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, intermediate).ok());
    EXPECT_EQ(stream->seqLength(), 8);
    EXPECT_TRUE(stream->isContextStream());
    EXPECT_EQ(stream->ppOutstandingResults(), 0);
    stream->ppChunkDispatched();
    const std::vector<PPStreamRoundSnapshot> final_round{{1, 4, false, true}};
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, final_round).ok());
    EXPECT_EQ(stream->seqLength(), 9);
    EXPECT_FALSE(stream->isContextStream());
    EXPECT_EQ(stream->ppOutstandingResults(), 0);
    EXPECT_THROW(processor.dispatchExecutionResult(StreamGroups({stream}), result, final_round), std::runtime_error);
    EXPECT_EQ(stream->seqLength(), 9);
}

TEST_F(PPBatchStreamProcessorTest, SnapshotCardinalityRejectsBeforeDispatch) {
    ResourceContext        resources;
    const auto             model_config = makeModelConfig();
    auto                   stream       = makeStream(resources, model_config, 902, {1, 2}, 1);
    PPBatchStreamProcessor processor(model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, true);
    PPExecutionResult      result;
    EXPECT_THROW(processor.dispatchExecutionResult(StreamGroups({stream}), result, {}), std::runtime_error);
    EXPECT_EQ(stream->seqLength(), 2);
    EXPECT_TRUE(stream->isContextStream());
}

TEST_F(PPBatchStreamProcessorTest, ErrorResultDrainsOwnedChunkWithoutTokenPayload) {
    ResourceContext resources;
    const auto      model_config = makeModelConfig();
    auto            stream       = makeStream(resources, model_config, 903, {1, 2, 3, 4}, 1);
    stream->enable_fast_gen_     = true;
    stream->ppChunkDispatched();
    stream->ppChunkDispatched();
    PPBatchStreamProcessor processor(model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, true);
    PPExecutionResult      result;
    result.request_ids = torch::tensor({903}, torch::kInt64);
    result.prompt_logits.resize(1);
    result.request_errors.emplace_back(ErrorCode::CANCELLED, "cancel while two chunks are pending");
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, {{1, 2, true, true}}).ok());
    EXPECT_EQ(stream->ppOutstandingResults(), 1);
    EXPECT_EQ(stream->seqLength(), 4);
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, {{1, 2, false, true}}).ok());
    EXPECT_EQ(stream->ppOutstandingResults(), 0);
    EXPECT_EQ(stream->seqLength(), 4);
}

TEST_F(PPBatchStreamProcessorTest, SnapshotOrderValidatedBeforeAnyStreamUpdate) {
    ResourceContext        resources;
    const auto             model_config = makeModelConfig();
    auto                   first        = makeStream(resources, model_config, 904, {1, 2}, 1);
    auto                   second       = makeStream(resources, model_config, 905, {3, 4}, 1);
    PPBatchStreamProcessor processor(model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, true);
    PPExecutionResult      result;
    result.request_ids   = torch::tensor({904, 999}, torch::kInt64);
    result.new_token_ids = intTensor({12, 13}).reshape({2, 1});
    result.prompt_logits.resize(2);
    result.request_errors.resize(2);
    const std::vector<PPStreamRoundSnapshot> snapshot{{1, 2, false, false}, {1, 2, false, false}};
    EXPECT_THROW(processor.dispatchExecutionResult(StreamGroups({first, second}), result, snapshot),
                 std::runtime_error);
    EXPECT_EQ(first->seqLength(), 2);
    EXPECT_TRUE(first->isContextStream());
    EXPECT_EQ(second->seqLength(), 2);
}

TEST_F(PPBatchStreamProcessorTest, DSparkChunkPolicyKeepsUnsupportedModesOnFullContext) {
    const char*                      key   = "RTP_LLM_DSPARK_CHUNKED_PREFILL";
    const auto                       old   = std::getenv(key);
    const std::optional<std::string> saved = old ? std::make_optional<std::string>(old) : std::nullopt;
    struct RestoreEnv {
        const char*                key;
        std::optional<std::string> value;
        ~RestoreEnv() {
            if (value) {
                setenv(key, value->c_str(), 1);
            } else {
                unsetenv(key);
            }
        }
    } restore{key, saved};
    auto params                                                         = makeMtpParams(3);
    params.parallelism_config.tp_size                                   = 4;
    params.parallelism_config.world_size                                = 8;
    params.parallelism_config.prefill_cp_config.method                  = CPRotateMethod::ALL_GATHER;
    params.runtime_config.fifo_scheduler_config.cp_force_single_prefill = true;
    auto supported                                                      = [&]() {
        return PPScheduler::supportsChunkedPrefill(
            params.runtime_config, params.pd_sep_config, params.parallelism_config, params.sp_config);
    };
    for (const int flag : {0, 1}) {
        setenv(key, flag ? "1" : "0", 1);
        for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
            params.sp_config.type = type;
            for (auto role : {RoleType::PREFILL, RoleType::DECODE, RoleType::PDFUSION}) {
                params.pd_sep_config.role_type = role;
                EXPECT_EQ(supported(),
                          type == SP_TYPE_NONE || (flag == 1 && type == SP_TYPE_DSPARK && role == RoleType::PREFILL));
            }
        }
    }
    params.sp_config.type                                               = SP_TYPE_DSPARK;
    params.pd_sep_config.role_type                                      = RoleType::PREFILL;
    params.runtime_config.fifo_scheduler_config.cp_force_single_prefill = false;
    EXPECT_FALSE(supported());
    params.runtime_config.fifo_scheduler_config.cp_force_single_prefill = true;
    params.parallelism_config.pp_size                                   = 1;
    EXPECT_FALSE(supported());
    params.parallelism_config.pp_size                  = 2;
    params.parallelism_config.prefill_cp_config.method = CPRotateMethod::PREFILL_CP;
    EXPECT_FALSE(supported());

    params.parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    auto cache = std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(cache->init());
    PPScheduler     scheduler(params.runtime_config,
                          params.model_config_,
                          params.pd_sep_config,
                          params.parallelism_config,
                          params.model_specific_config,
                          params.sp_config,
                          cache);
    ResourceContext resources;
    resources.cache_manager  = cache;
    auto stream              = makeStream(resources, params.model_config_, 914, {1, 2, 3, 4, 5, 6, 7, 8}, 0);
    stream->enable_fast_gen_ = true;
    stream->resetChunkLen(4, 8);
    stream->ppChunkDispatched();
    stream->ppChunkDispatched();
    scheduler.running_streams_.push_back(stream);
    EXPECT_TRUE(scheduler.evaluateRunningStreams().empty());
    stream->ppResultReturned();
    stream->resetChunkLen(8, 8);
    EXPECT_TRUE(scheduler.evaluateRunningStreams().empty());
    stream->reportError(ErrorCode::CANCELLED, "cancel while the final chunk is pending");
    EXPECT_TRUE(scheduler.evaluateRunningStreams().empty());
    EXPECT_EQ(scheduler.running_streams_.size(), 1u);
    stream->ppResultReturned();
    EXPECT_TRUE(scheduler.evaluateRunningStreams().empty());
    EXPECT_TRUE(scheduler.running_streams_.empty());
}

TEST_F(PPBatchStreamProcessorTest, ChunkDispatchMaterializesSparseStateAndPreservesInflightTails) {
    for (const bool exhausted : {false, true}) {
        auto params                    = makeMtpParams(3);
        params.sp_config.type          = SP_TYPE_NONE;
        params.pd_sep_config.role_type = RoleType::PREFILL;
        auto cache                     = std::make_shared<KVCacheManager>(
            test::makeSimpleHybridMhaCacheConfig(2, exhausted ? 10 : 32, 4, DataType::TYPE_FP16, 1));
        ASSERT_TRUE(cache->init());
        const auto      initial_free = cache->freeBlocksNum();
        PPScheduler     scheduler(params.runtime_config,
                              params.model_config_,
                              params.pd_sep_config,
                              params.parallelism_config,
                              params.model_specific_config,
                              params.sp_config,
                              cache);
        ResourceContext resources;
        resources.cache_manager = cache;
        resources.role_type     = RoleType::PREFILL;
        auto stream             = makeStream(resources, params.model_config_, 917, std::vector<int32_t>(32, 1), 0);
        stream->generateConfig()->reuse_cache = false;
        stream->enable_fast_gen_              = true;
        stream->fast_gen_chunk_len_           = 8;
        stream->resetChunkLen(0, 32);
        ASSERT_TRUE(stream->initKVBlock().ok());
        const auto full = stream->kvCachePtr()->blocks(0, 1);
        ASSERT_EQ(full.size(), 8u);
        ASSERT_TRUE(isNullBlockIdx(stream->kvCachePtr()->blocks(0, 0)[1]));
        scheduler.running_streams_.push_back(stream);
        auto first = scheduler.schedule();
        ASSERT_TRUE(first.ok());
        if (exhausted) {
            EXPECT_TRUE(first->streams.empty());
            EXPECT_TRUE(stream->hasError());
            EXPECT_FALSE(stream->isPPInflight());
            EXPECT_EQ(stream->ppOutstandingResults(), 0);
            auto retired = scheduler.schedule();
            ASSERT_TRUE(retired.ok());
            EXPECT_TRUE(retired->streams.empty());
            EXPECT_TRUE(scheduler.empty());
        } else {
            ASSERT_EQ(first->streams.size(), 1u);
            ASSERT_EQ(stream->currentChunkLen(), 8);
            const auto first_tail = stream->kvCachePtr()->blocks(0, 0)[1];
            ASSERT_FALSE(isNullBlockIdx(first_tail));
            stream->clearPPInflight();
            auto second = scheduler.schedule();
            ASSERT_TRUE(second.ok());
            ASSERT_EQ(second->streams.size(), 1u);
            EXPECT_EQ(stream->currentChunkLen(), 16);
            EXPECT_EQ(stream->ppOutstandingResults(), 2);
            EXPECT_EQ(stream->kvCachePtr()->blocks(0, 0)[1], first_tail);
            EXPECT_FALSE(isNullBlockIdx(stream->kvCachePtr()->blocks(0, 0)[3]));
            EXPECT_EQ(stream->kvCachePtr()->blocks(0, 1), full);
            stream->ppResultReturned();
            stream->ppResultReturned();
            stream->clearPPInflight();
            stream->releaseResource();
        }
        EXPECT_EQ(cache->freeBlocksNum(), initial_free);
    }
}

TEST_F(PPBatchStreamProcessorTest, CPSingletonLimitAppliesToRescheduledChunks) {
    for (const auto type : {SP_TYPE_NONE, SP_TYPE_DSPARK}) {
        auto params                                                         = makeMtpParams(3);
        params.sp_config.type                                               = type;
        params.pd_sep_config.role_type                                      = RoleType::PREFILL;
        params.parallelism_config.tp_size                                   = 4;
        params.parallelism_config.world_size                                = 8;
        params.parallelism_config.prefill_cp_config.method                  = CPRotateMethod::ALL_GATHER;
        params.runtime_config.fifo_scheduler_config.cp_force_single_prefill = true;
        auto cache = std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
        ASSERT_TRUE(cache->init());
        PPScheduler     scheduler(params.runtime_config,
                              params.model_config_,
                              params.pd_sep_config,
                              params.parallelism_config,
                              params.model_specific_config,
                              params.sp_config,
                              cache);
        ResourceContext resources;
        resources.cache_manager = cache;
        auto first              = makeStream(resources, params.model_config_, 915, {1, 2, 3, 4, 5, 6, 7, 8}, 0);
        auto second             = makeStream(resources, params.model_config_, 916, {8, 7, 6, 5, 4, 3, 2, 1}, 0);
        for (const auto& stream : {first, second}) {
            stream->enable_fast_gen_ = true;
            stream->resetChunkLen(4, 8);
            scheduler.running_streams_.push_back(stream);
        }
        auto ready = scheduler.evaluateRunningStreams();
        ASSERT_EQ(ready.size(), 1u);
        EXPECT_EQ(ready.front(), first);
        EXPECT_EQ(second->currentChunkLen(), 4);
        EXPECT_EQ(second->ppOutstandingResults(), 0);

        first->setPPInflight();
        ready = scheduler.evaluateRunningStreams();
        ASSERT_EQ(ready.size(), 1u);
        EXPECT_EQ(ready.front(), second);
        first->clearPPInflight();

        second->reportError(ErrorCode::CANCELLED, "cancel a deferred ready chunk");
        ready = scheduler.evaluateRunningStreams();
        ASSERT_EQ(ready.size(), 1u);
        EXPECT_EQ(ready.front(), first);
        ASSERT_EQ(scheduler.running_streams_.size(), 1u);
        EXPECT_EQ(scheduler.finished_request_ids_, (std::vector<int64_t>{916}));
    }
}

TEST_F(PPBatchStreamProcessorTest, ContextBatchLimitAppliesToRescheduledChunks) {
    auto params                                                        = makeMtpParams(3);
    params.sp_config.type                                              = SP_TYPE_NONE;
    params.pd_sep_config.role_type                                     = RoleType::PREFILL;
    params.runtime_config.fifo_scheduler_config.max_context_batch_size = 2;
    auto cache = std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(2, 16, 4, DataType::TYPE_FP16));
    ASSERT_TRUE(cache->init());
    PPScheduler     scheduler(params.runtime_config,
                          params.model_config_,
                          params.pd_sep_config,
                          params.parallelism_config,
                          params.model_specific_config,
                          params.sp_config,
                          cache);
    ResourceContext resources;
    resources.cache_manager = cache;
    std::vector<GenerateStreamPtr> streams;
    for (int64_t id = 930; id < 933; ++id) {
        auto stream              = makeStream(resources, params.model_config_, id, {1, 2, 3, 4, 5, 6, 7, 8}, 0);
        stream->enable_fast_gen_ = true;
        stream->resetChunkLen(4, 8);
        scheduler.running_streams_.push_back(stream);
        streams.push_back(stream);
    }
    auto ready = scheduler.evaluateRunningStreams();
    ASSERT_EQ(ready.size(), 2u);
    EXPECT_EQ(ready.front(), streams[0]);
    EXPECT_EQ(ready.back(), streams[1]);
    EXPECT_EQ(streams[2]->ppOutstandingResults(), 0);

    for (const auto& stream : ready) {
        stream->setPPInflight();
    }
    ready = scheduler.evaluateRunningStreams();
    ASSERT_EQ(ready.size(), 1u);
    EXPECT_EQ(ready.front(), streams[2]);
}

TEST_F(PPBatchStreamProcessorTest, MixedMtpChunksSampleOnlyFinalRows) {
    auto params = makeMtpParams(3);
    params.pd_sep_config.role_type = RoleType::PREFILL;
    PPExecutor executor(params, nullptr, true);
    executor.chunked_prefill_enabled_ = true;
    std::list<GenerateStreamPtr> streams{
        makeStream(ResourceContext{}, params.model_config_, 901, {1, 2, 3, 4, 5, 6, 7, 8}, 0),
        makeStream(ResourceContext{}, params.model_config_, 902, {9, 10, 11, 12}, 0),
        makeStream(ResourceContext{}, params.model_config_, 903, {21, 22, 23, 24, 25, 26, 27, 28}, 0),
        makeStream(ResourceContext{}, params.model_config_, 904, {31, 32, 33, 34}, 0),
    };
    for (const auto& stream : streams) {
        stream->enable_fast_gen_ = true;
        stream->resetChunkLen(4, stream->inputLength());
        stream->generateConfig()->pd_separation = true;
        stream->generateConfig()->do_sample = false;
        stream->generateConfig()->top_k = 1;
    }
    auto plan = executor.buildPlan(StreamGroups(streams), {});
    ASSERT_TRUE(plan.ok());
    EXPECT_EQ(tensorToVector<bool>(plan->intermediate_chunk_mask), (std::vector<bool>{true, false, true, false}));
    EXPECT_EQ(tensorToVector<bool>(plan->model_input.request_pd_separation), (std::vector<bool>{false, true, false, true}));
    EXPECT_EQ(tensorToVector<int32_t>(plan->draft_next_token_ids), (std::vector<int32_t>{5, -1, 25, -1}));
    auto restored = pp_serialization::deserializePlan(pp_serialization::serializePlan(*plan, false));
    EXPECT_TRUE(torch::equal(restored.intermediate_chunk_mask, plan->intermediate_chunk_mask));
    const auto selected = selectPPSamplingRows(plan->sampling_plan, torch::tensor({1, 3}, torch::kInt64));
    EXPECT_EQ(tensorToVector<int64_t>(selected.request_ids), (std::vector<int64_t>{902, 904}));
    GptModelOutputs output;
    output.logits = torch::full({4, 64}, std::numeric_limits<float>::quiet_NaN(),
                                torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    output.logits[1].zero_(); output.logits[1][13] = 100;
    output.logits[3].zero_(); output.logits[3][15] = 100;
    PPExecutionResult result;
    executor.sampleTokens(*plan, output, result);
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{0, 1, 0, 1}));
    EXPECT_EQ(result.new_token_ids[1][0].item<int32_t>(), 13);
    EXPECT_EQ(result.new_token_ids[3][0].item<int32_t>(), 15);
    EXPECT_EQ(executor.sampling_states_.size(), 2u);
    EXPECT_EQ(executor.sampling_states_.count(901), 0u);
    EXPECT_EQ(executor.sampling_states_.count(903), 0u);
    EXPECT_FALSE(result.request_errors[0].hasError());
    EXPECT_FALSE(result.request_errors[2].hasError());
    EXPECT_NO_THROW(executor.advanceSamplingStates(plan->sampling_plan, result));
}

TEST_F(PPBatchStreamProcessorTest, MtpChunkLookaheadComesFromPromptAndKeepsPositions) {
    auto params = makeMtpParams(3);
    params.pd_sep_config.role_type = RoleType::PREFILL;
    PPExecutor executor(params, nullptr, true);
    executor.chunked_prefill_enabled_ = true;
    auto stream = makeStream(ResourceContext{}, params.model_config_, 909, {1, 2, 3, 4, 5, 6, 7, 8}, 0);
    stream->enable_fast_gen_ = true;
    stream->resetChunkLen(4, 8);
    stream->generate_input_->generate_config->pd_separation = true;
    auto plan = executor.buildPlan(StreamGroups({stream}), {});
    ASSERT_TRUE(plan.ok());
    ASSERT_TRUE((plan->intermediate_chunk_mask.defined() && plan->intermediate_chunk_mask.any().item<bool>()));
    EXPECT_EQ(tensorToVector<int32_t>(plan->draft_next_token_ids), (std::vector<int32_t>{5}));
    EXPECT_FALSE(plan->model_input.request_pd_separation.any().item<bool>());
    const auto restored = pp_serialization::deserializePlan(pp_serialization::serializePlan(*plan, false));
    EXPECT_TRUE(torch::equal(restored.draft_next_token_ids, plan->draft_next_token_ids));

    auto input = plan->model_input;
    input.combo_position_ids = intTensor({0, 1, 2, 3});
    const auto positions = executor.batch_stream_processor_->gatherDraftNextPositionIds(StreamGroups({stream}), input);
    EXPECT_EQ(tensorToVector<int32_t>(positions), (std::vector<int32_t>{4}));
    const auto hidden = torch::zeros({4, 4}, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA));
    executor.prepareDraftPrefillAfterTargetPrefill(input, hidden, plan->draft_next_token_ids, positions);
    EXPECT_EQ(tensorToVector<int32_t>(input.combo_tokens), (std::vector<int32_t>{2, 3, 4, 5}));
    EXPECT_EQ(tensorToVector<int32_t>(input.combo_position_ids), (std::vector<int32_t>{1, 2, 3, 4}));

    ASSERT_TRUE(stream->acquireCapacity(4).ok());
    const auto final_plan = executor.buildPlan(StreamGroups({stream}), {});
    ASSERT_TRUE(final_plan.ok());
    EXPECT_FALSE((final_plan->intermediate_chunk_mask.defined() && final_plan->intermediate_chunk_mask.any().item<bool>()));
    EXPECT_FALSE(final_plan->draft_next_token_ids.defined());
}

TEST_F(PPBatchStreamProcessorTest, DSparkChunkPlanDefersPublicationAndSampling) {
    auto params                              = makeMtpParams(3);
    params.sp_config.type                    = SP_TYPE_DSPARK;
    params.sp_config.sp_dspark_mask_token_id = 63;
    params.pd_sep_config.role_type           = RoleType::PREFILL;
    PPExecutor executor(params, nullptr, true);
    executor.chunked_prefill_enabled_ = true;
    auto stream              = makeStream(ResourceContext{}, params.model_config_, 910, {1, 2, 3, 4, 5, 6, 7, 8}, 0);
    stream->enable_fast_gen_ = true;
    stream->resetChunkLen(4, 8);
    stream->generate_input_->generate_config->pd_separation = true;
    auto plan                                               = executor.buildPlan(StreamGroups({stream}), {});
    ASSERT_TRUE(plan.ok());
    EXPECT_TRUE((plan->intermediate_chunk_mask.defined() && plan->intermediate_chunk_mask.any().item<bool>()));
    EXPECT_FALSE(plan->model_input.request_pd_separation.any().item<bool>());
    auto restored = pp_serialization::deserializePlan(pp_serialization::serializePlan(*plan, false));
    EXPECT_TRUE((restored.intermediate_chunk_mask.defined() && restored.intermediate_chunk_mask.any().item<bool>()));
    EXPECT_EQ(tensorToVector<int64_t>(restored.pd_publish_begin), (std::vector<int64_t>{0}));
    EXPECT_FALSE(restored.model_input.request_pd_separation.any().item<bool>());
    PPExecutionResult result;
    executor.sampleTokens(restored, GptModelOutputs{}, result);
    EXPECT_TRUE(executor.sampling_states_.empty());
    EXPECT_EQ(result.new_token_ids.numel(), 0);
    EXPECT_EQ(tensorToVector<int32_t>(result.new_token_lengths), (std::vector<int32_t>{0}));
    EXPECT_EQ(tensorToVector<int64_t>(result.request_ids), (std::vector<int64_t>{910}));

    auto  draft           = std::make_unique<RecordingDSparkModel>(3);
    auto* recorded        = draft.get();
    executor.draft_model_ = std::move(draft);
    const auto features = torch::arange(16, torch::TensorOptions(torch::kFloat32).device(torch::kCUDA)).reshape({4, 4});
    const auto proposals = executor.runDraftStep(
        restored.model_input, {}, features, result.new_token_ids, result.new_token_lengths, false);
    ASSERT_EQ(recorded->inputs.size(), 1u);
    EXPECT_EQ(recorded->inputs[0].dspark_call_phase, DSparkCallPhase::COMMIT);
    EXPECT_TRUE(torch::equal(recorded->inputs[0].last_hidden_states, features));
    EXPECT_FALSE(recorded->inputs[0].request_pd_separation.any().item<bool>());
    EXPECT_FALSE(proposals.defined());

    ASSERT_TRUE(stream->acquireCapacity(4).ok());
    auto final_plan = executor.buildPlan(StreamGroups({stream}), {});
    ASSERT_TRUE(final_plan.ok());
    EXPECT_FALSE((final_plan->intermediate_chunk_mask.defined() && final_plan->intermediate_chunk_mask.any().item<bool>()));
    EXPECT_TRUE(final_plan->model_input.request_pd_separation.all().item<bool>());
    EXPECT_EQ(tensorToVector<int64_t>(final_plan->pd_publish_begin), (std::vector<int64_t>{4}));
    EXPECT_EQ(tensorToVector<int32_t>(final_plan->model_input.prefix_lengths), (std::vector<int32_t>{4}));
    EXPECT_EQ(tensorToVector<int32_t>(final_plan->model_input.input_lengths), (std::vector<int32_t>{4}));
}

TEST_F(PPBatchStreamProcessorTest, DSparkDelayedChunkResultRetainsContextUntilFinalCommit) {
    const auto model_config  = makeModelConfig();
    auto       stream        = makeStream(ResourceContext{}, model_config, 911, {1, 2, 3, 4, 5, 6, 7, 8}, 0);
    stream->enable_fast_gen_ = true;
    stream->resetChunkLen(8, 8);
    stream->ppChunkDispatched();
    stream->ppChunkDispatched();
    auto buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
    buffer->tokens = torch::zeros({1, 4}, torch::kInt32);
    stream->setSPOutputBuffer(buffer);
    PPBatchStreamProcessor processor(
        model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, true, SP_TYPE_DSPARK);
    PPExecutionResult result;
    result.request_ids       = torch::tensor({911}, torch::kInt64);
    result.new_token_lengths = intTensor({0});
    result.prompt_logits.resize(1);
    result.request_errors.resize(1);
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, {{1, 4, true, true}}).ok());
    EXPECT_EQ(stream->seqLength(), 8);
    EXPECT_TRUE(stream->isContextStream());
    EXPECT_EQ(stream->ppOutstandingResults(), 1);
    result.new_token_ids     = intTensor({12}).reshape({1, 1});
    result.new_token_lengths = intTensor({1});
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, {{1, 4, false, true}}).ok());
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8, 12}));
    EXPECT_FALSE(stream->isContextStream());
    EXPECT_EQ(stream->ppOutstandingResults(), 0);
    EXPECT_THROW(processor.dispatchExecutionResult(StreamGroups({stream}), result, {{1, 4, false, true}}),
                 std::runtime_error);
    EXPECT_EQ(stream->seqLength(), 9);
}

TEST_F(PPBatchStreamProcessorTest, DSparkCancelledChunksDrainWithoutPublishingTokens) {
    const auto model_config  = makeModelConfig();
    auto       stream        = makeStream(ResourceContext{}, model_config, 912, {1, 2, 3, 4}, 0);
    stream->enable_fast_gen_ = true;
    stream->ppChunkDispatched();
    stream->ppChunkDispatched();
    PPBatchStreamProcessor processor(
        model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, true, SP_TYPE_DSPARK);
    PPExecutionResult result;
    result.request_ids       = torch::tensor({912}, torch::kInt64);
    result.new_token_lengths = intTensor({0});
    result.prompt_logits.resize(1);
    result.request_errors.emplace_back(ErrorCode::CANCELLED, "cancel with target and draft chunks pending");
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, {{1, 2, true, true}}).ok());
    EXPECT_EQ(stream->ppOutstandingResults(), 1);
    EXPECT_TRUE(stream->isContextStream());
    EXPECT_TRUE(stream->hasError());
    ASSERT_TRUE(processor.dispatchExecutionResult(StreamGroups({stream}), result, {{1, 2, false, true}}).ok());
    EXPECT_EQ(stream->ppOutstandingResults(), 0);
    EXPECT_EQ(stream->seqLength(), 4);
}

TEST_F(PPBatchStreamProcessorTest, DSparkRejectedChunkReturnsOnlyItsOwnReservation) {
    auto params                              = makeMtpParams(3);
    params.sp_config.type                    = SP_TYPE_DSPARK;
    params.sp_config.sp_dspark_mask_token_id = 63;
    params.pd_sep_config.role_type           = RoleType::PREFILL;
    PPExecutor executor(params, nullptr, true);
    executor.chunked_prefill_enabled_ = true;
    auto stream                       = makeStream(ResourceContext{}, params.model_config_, 913, {1, 2, 3, 4}, 0);
    stream->enable_fast_gen_          = true;
    stream->ppChunkDispatched();
    stream->ppChunkDispatched();
    stream->setPPInflight();
    auto processor                            = std::make_shared<RecordingLogitsProcessor>();
    processor->mtp_supported                  = false;
    stream->sampling_state_.logits_processors = {processor};
    std::list<GenerateStreamPtr> streams{stream};
    executor.prepareStreams(streams);
    EXPECT_TRUE(streams.empty());
    EXPECT_TRUE(stream->hasError());
    EXPECT_FALSE(stream->isPPInflight());
    EXPECT_EQ(stream->ppOutstandingResults(), 1);
    EXPECT_TRUE(stream->isContextStream());
}

}  // namespace rtp_llm
