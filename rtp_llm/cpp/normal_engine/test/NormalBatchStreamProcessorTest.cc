#include "kmonitor/client/MetricType.h"
#include "kmonitor/client/core/MetricsRecord.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/metrics/ServiceStatus.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <functional>
#include <exception>
#include <future>
#include <limits>
#include <list>
#include "rtp_llm/cpp/cache/test/TestLayoutSpec.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/observability/ExecutionRecorder.h"
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include "torch/csrc/autograd/profiler_kineto.h"
#include "torch/all.h"
#include "gtest/gtest.h"

#define private public
#define protected public
#include "rtp_llm/cpp/normal_engine/NormalBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/normal_engine/NormalExecutor.h"
#include "rtp_llm/cpp/normal_engine/AsyncRunner.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/models/Sampler.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/models/logits_processor/MultiSeqLogitsProcessor.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/cache/MHAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/MLAKVCacheSpec.h"
#include "rtp_llm/cpp/cache/LinearKVCacheSpec.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/cache/OpaqueKVCacheSpec.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_base.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_runner.h"

#if USING_CUDA
#include <cuda_runtime_api.h>
#endif

using namespace std;

namespace rtp_llm {

template<typename T>
std::vector<T> toVec(const torch::Tensor& t) {
    auto c = t.is_cuda() ? t.cpu().contiguous() : t.contiguous();
    return std::vector<T>(c.data_ptr<T>(), c.data_ptr<T>() + c.numel());
}

static torch::Tensor hostIntBuffer(std::vector<int32_t> data) {
    return torch::tensor(data, torch::kInt32);
}

class ScopedEnvVar {
public:
    ScopedEnvVar(const char* name, const char* value): name_(name) {
        const char* old_value = std::getenv(name_);
        if (old_value != nullptr) {
            old_value_ = old_value;
            had_value_ = true;
        }
        setenv(name_, value, 1);
    }

    ~ScopedEnvVar() {
        if (had_value_) {
            setenv(name_, old_value_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }

private:
    const char* name_;
    std::string old_value_;
    bool        had_value_ = false;
};

static void initFullCacheConfig(CacheConfig& cache_config, int layer_num) {
    auto spec = std::make_shared<MHAKVCacheSpec>();
    spec->tag = "default";
    std::vector<int> layer_ids(static_cast<size_t>(layer_num));
    std::iota(layer_ids.begin(), layer_ids.end(), 0);

    test::setGroupedSpecs(cache_config,
                          {spec},
                          static_cast<uint32_t>(static_cast<uint32_t>(layer_num)),
                          {layer_ids},
                          {CacheGroupType::FULL},
                          {"default"});
}

class NormalBatchStreamProcessorTest: public DeviceTestBase {
protected:
    struct ScopedServingMetrics {
        ScopedServingMetrics() {
            startKmonServiceStatus(nullptr);
            setKmonServiceServing(true);
        }
        ~ScopedServingMetrics() {
            stopKmonServiceStatus();
        }
    };

    static double captureMetricValue(const kmonitor::MetricsReporterPtr& reporter,
                                     kmonitor::MutableMetric* metric,
                                     bool require_sample = false) {
        auto  tags  = kmonTagsWithServiceStatus(&reporter->getTags());
        auto* value = metric->DeclareMetric(&tags);
        if (!value) {
            ADD_FAILURE() << "failed to declare capture metric";
            return 0;
        }
        kmonitor::MetricsRecord record(nullptr, nullptr, 0);
        value->Snapshot(&record, 1000);
        metric->UndeclareMetric(value);
        if (require_sample) {
            EXPECT_FALSE(record.Values().empty());
        }
        if (record.Values().empty()) {
            return 0;
        }
        EXPECT_EQ(record.Values().size(), 1u);
        return std::stod(record.Values().front()->Value());
    }

    static ModelConfig makeLogprobsModelConfig(int vocab_size = 4) {
        ModelConfig model_config;
        model_config.max_seq_len                 = 16;
        model_config.vocab_size                  = vocab_size;
        model_config.num_layers                  = 1;
        model_config.special_tokens.eos_token_id = -1;
        return model_config;
    }

    static std::unique_ptr<NormalBatchStreamProcessor> makeLogprobsProcessor(const ModelConfig& model_config) {
        PDSepConfig                 pd_sep_config;
        ProfilingDebugLoggingConfig profiling_debug_logging_config;
        CacheConfig                 cache_config;
        initFullCacheConfig(cache_config, model_config.num_layers);
        return std::make_unique<NormalBatchStreamProcessor>(
            model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false);
    }

    static std::shared_ptr<NormalGenerateStream>
    makeLogprobsStream(const ModelConfig&                   model_config,
                       int                                  max_new_tokens,
                       bool                                 is_streaming,
                       const std::vector<std::vector<int>>& stop_words_list     = {},
                       bool                                 in_think_mode       = false,
                       const std::vector<int>&              end_think_token_ids = {}) {
        auto query                 = std::make_shared<GenerateInput>();
        query->input_ids           = hostIntBuffer({0});
        query->generate_config     = std::make_shared<GenerateConfig>();
        auto& config               = *query->generate_config;
        config.max_new_tokens      = max_new_tokens;
        config.is_streaming        = is_streaming;
        config.ignore_eos          = true;
        config.stop_words_list     = stop_words_list;
        config.in_think_mode       = in_think_mode;
        config.end_think_token_ids = end_think_token_ids;
        ResourceContext resource_context;
        RuntimeConfig   runtime_config;
        auto            stream =
            std::make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    }

    static absl::Status dispatchLogprobsStep(const NormalBatchStreamProcessor&   processor,
                                             const std::list<GenerateStreamPtr>& streams,
                                             const torch::Tensor&                raw_logits,
                                             const std::vector<int32_t>&         sampled_tokens,
                                             std::shared_ptr<RecordedBatch>      recorded_batch = nullptr) {
        StreamGroups stream_groups(streams);
        MergedOutput outputs;
        outputs.recorded_batch      = std::move(recorded_batch);
        outputs.model_output.logits = raw_logits.to(torch::kCUDA);
        outputs.sampler_output.token_ids =
            torch::tensor(sampled_tokens, torch::kInt32).reshape({(int64_t)sampled_tokens.size(), 1});
        return processor.dispatch(stream_groups, outputs);
    }

    static EngineInitParams makeExecutorParams(int worker_count) {
        EngineInitParams params;
        params.model_id                                          = 0;
        params.model_config_.max_seq_len                         = 128;
        params.model_config_.vocab_size                          = 128;
        params.model_config_.input_vocab_size                    = 128;
        params.model_config_.num_layers                          = 1;
        params.model_config_.attn_config.head_num                = 2;
        params.model_config_.attn_config.kv_head_num             = 2;
        params.model_config_.attn_config.size_per_head           = 64;
        params.model_config_.hidden_size                         = 128;
        params.model_config_.attn_config.tokens_per_block        = 2;
        params.model_config_.attn_config.kernel_tokens_per_block = 2;
        params.runtime_config.output_dispatcher_worker_count     = worker_count;
        params.py_model                                          = py::none();
        return params;
    }

    static ModelConfig makeOutputVocabModelConfig(std::vector<int64_t> output_vocab_ids = {0, 2, 7},
                                                  int64_t              padded_size      = 0) {
        ModelConfig model_config;
        model_config.max_seq_len      = 8;
        model_config.vocab_size       = 10;
        model_config.num_layers       = 1;
        model_config.output_vocab_ids = std::move(output_vocab_ids);
        model_config.output_vocab_padded_size =
            padded_size > 0 ? padded_size : static_cast<int64_t>(model_config.output_vocab_ids.size());
        return model_config;
    }
};

class OutputDispatchTest: public NormalBatchStreamProcessorTest, public ::testing::WithParamInterface<int> {};

INSTANTIATE_TEST_SUITE_P(SerialAndParallel, OutputDispatchTest, ::testing::Values(0, 2));


TEST_P(OutputDispatchTest, testDispatchPreservesCpuProfilingAndAsyncDisableGuard) {
    namespace tap = torch::autograd::profiler;
    namespace tpi = torch::profiler::impl;

    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 2;
    model_config.num_layers  = 1;
    RuntimeConfig          runtime_config;
    NormalOutputDispatcher dispatcher({}, GetParam());
    AsyncRunner            runner(cuda_graph::graphGetStreamFromPool(true));

    // Reuse the same workers across profiler sessions and the disabled async
    // path, checking that TLS is both installed and restored for each task.
    for (bool stream_async : {false, true, false}) {
        SCOPED_TRACE(stream_async);
        std::list<GenerateStreamPtr> streams;
        for (int input_token : {0, 1}) {
            auto query             = make_shared<GenerateInput>();
            query->input_ids       = hostIntBuffer({input_token});
            query->generate_config = make_shared<GenerateConfig>();
            auto stream =
                make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
            stream->generate_status_->status = StreamState::RUNNING;
            streams.push_back(stream);
        }
        StreamGroups stream_groups(streams);
        MergedOutput outputs;
        outputs.sampler_output.token_ids = torch::tensor({1, 0}, torch::kInt32).reshape({2, 1});
        outputs.sampler_output.success   = torch::tensor({true, true}, torch::kBool);

        tpi::ProfilerConfig               config(tpi::ProfilerState::KINETO, /*report_input_shapes=*/false);
        const std::set<tpi::ActivityType> activities{tpi::ActivityType::CPU};
        tap::prepareProfiler(config, activities);
        tap::enableProfiler(config, activities);
        absl::Status status;
        try {
            auto dispatch = [&] { status = dispatcher.dispatch(stream_groups, outputs); };
            if (stream_async) {
                runner.launch(dispatch);
                runner.sync(cuda_graph::graphGetCurrentStream());
            } else {
                dispatch();
            }
        } catch (...) {
            tap::disableProfiler();
            throw;
        }
        auto trace = tap::disableProfiler();
        ASSERT_TRUE(status.ok());
        ASSERT_NE(trace, nullptr);
        size_t update_events = 0;
        for (const auto& event : trace->events()) {
            if (event.name().find("GenerateStream::update(") != std::string::npos) {
                ++update_events;
                EXPECT_EQ(event.startThreadId() == at::RecordFunction::currentThreadId(), GetParam() == 0);
            }
        }
        EXPECT_EQ(update_events, stream_async ? 0u : 2u);
        for (const auto& stream : streams) {
            EXPECT_FALSE(stream->hasError());
            EXPECT_EQ(stream->seqLength(), 2);
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, testDispatchWorkersOnlyCreatedOnOutputRank) {
    for (int rank : {0, 1}) {
        SCOPED_TRACE(rank);
        EngineInitParams params;
        params.model_config_.max_seq_len                     = 8;
        params.model_config_.vocab_size                      = 10;
        params.model_config_.num_layers                      = 1;
        params.model_config_.attn_config.head_num            = 2;
        params.model_config_.attn_config.kv_head_num         = 2;
        params.model_config_.attn_config.size_per_head       = 64;
        params.model_config_.hidden_size                     = 128;
        params.parallelism_config.tp_size                    = 2;
        params.parallelism_config.tp_rank                    = rank;
        params.runtime_config.output_dispatcher_worker_count = 2;
        params.py_model                                      = py::none();
        // Exercise the executor constructor without starting TP collectives.
        NormalExecutor executor(params, nullptr);
        const auto&    pool = executor.batch_stream_processor_->output_dispatcher_->thread_pool_;
        if (rank == 0) {
            ASSERT_NE(pool, nullptr);
            EXPECT_EQ(pool->getThreadNum(), 2u);
        } else {
            EXPECT_EQ(pool, nullptr);
        }
    }
}

TEST_P(OutputDispatchTest, testExecutorUsesGatheredCaptureAndLmHeadModes) {
    class CaptureModel: public ModelBase {
    public:
        GptModelOutputs forward(const GptModelInputs& inputs) override {
            ++forward_count;
            EXPECT_EQ(inputs.skip_lm_head, expected_prefill_only);
            EXPECT_EQ(inputs.capture_hidden_states, expected_capture_hidden_states);
            if (fail_forward) {
                throw std::runtime_error("canonical model forward failed");
            }
            GptModelOutputs output;
            output.generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::REPLAYED;
            // No logits at all for target-only prefill: entering the sampler is a regression.
            if (!inputs.skip_lm_head) {
                output.logits = torch::zeros({inputs.lm_output_indexes.size(0), 128},
                                             torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
            }
            return output;
        }

        bool expected_prefill_only          = true;
        bool expected_capture_hidden_states = false;
        bool fail_forward                   = false;

        int  forward_count         = 0;
    };

    struct TestCase {
        const char* name;
        int         first_max_new_tokens;
        int         second_max_new_tokens;
        bool        first_has_error;
        bool        second_is_decode;
        bool        expected_prefill_only;
        bool        expected_capture_hidden_states;
        bool        capture_hidden_states;
        bool        first_is_decode             = false;
        int         first_num_return_sequences  = 1;
        int         second_num_return_sequences = 1;
        bool        admit_capture               = true;
        bool        capture_configured          = true;
        bool        fail_forward                = false;
        bool        reuse_cache                 = false;
    };
    const std::vector<TestCase> cases = {
        {"prefill-only-legacy", 0, 0, false, false, true, true, false},
        {"prefill-only-required", 0, 0, false, false, true, true, true},
        {"prefill-only-required-without-admission", 0, 0, false, false, true, false, true, false, 1, 1, false},
        {"prefill-only-required-without-global-config",
         0,
         0,
         false,
         false,
         true,
         false,
         true,
         false,
         1,
         1,
         true,
         false},
        {"generation-context-default", 1, 1, false, false, false, false, false},
        {"generation-context-explicit-capture", 1, 1, false, false, false, true, true},
        {"generation-context-reuse-conflict",
         1,
         1,
         false,
         false,
         false,
         false,
         true,
         false,
         1,
         1,
         true,
         true,
         false,
         true},
        {"generation-context-without-admission", 1, 1, false, false, false, false, true, false, 1, 1, false},
        {"generation-context-without-global-config", 1, 1, false, false, false, false, true, false, 1, 1, true, false},
        {"multi-sequence-generation-context", 1, 1, false, false, false, false, true, false, 1, 2},
        {"failed-prefill-before-generation", 0, 1, true, false, false, false, true},
        {"failed-prefill-before-decode-generation", 0, 1, true, true, false, false, true},
        {"decode-prefill-precedes-context-generation", 1, 0, false, true, true, false, true},
        {"decode-generation-precedes-context-prefill", 0, 1, false, true, false, false, true},
        {"errored-context-disables-capture", 1, 0, true, false, true, false, true},
        {"decode-only-does-not-capture", 1, 1, false, true, false, false, true, true},
        {"generation-forward-failure", 1, 1, false, false, false, true, true, false, 1, 1, true, true, true},
        {"prefill-only-forward-failure", 0, 0, false, false, true, true, false, false, 1, 1, true, true, true},
        {"forward-failure-preserves-existing-error",
         1,
         0,
         true,
         false,
         true,
         false,
         true,
         false,
         1,
         1,
         true,
         true,
         true},
    };
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        auto           params = makeExecutorParams(GetParam());
        params.model_config_.hidden_state_capture_layer_ids =
            test_case.capture_configured ? std::vector<int64_t>{0} : std::vector<int64_t>{};
        NormalExecutor executor(params, nullptr);
        // Use the normal gather path so generation-context capture is exercised.
        executor.setBatchProcessor(std::make_unique<NormalBatchStreamProcessor>(params.model_config_,
                                                                                params.pd_sep_config,
                                                                                params.profiling_debug_logging_config,
                                                                                CacheConfig(),
                                                                                /*module_id=*/0,
                                                                                false,
                                                                                GetParam()));
        auto  model                  = std::make_unique<CaptureModel>();
        auto* observed_model         = model.get();
        model->expected_prefill_only = test_case.expected_prefill_only;
        model->expected_capture_hidden_states = test_case.expected_capture_hidden_states;
        model->fail_forward                   = test_case.fail_forward;

        executor.setModel(std::move(model));

        ResourceContext resource_context;
        int64_t         next_request_id = 1000;
        auto            make_stream     = [&](int max_new_tokens, int num_return_sequences) {
            auto query                             = make_shared<GenerateInput>();
            query->request_id                             = next_request_id++;
            query->input_ids                       = hostIntBuffer({1, 2});
            query->generate_config                 = make_shared<GenerateConfig>();
            query->generate_config->max_new_tokens = max_new_tokens;
            query->generate_config->capture_hidden_states = test_case.capture_hidden_states;
            query->generate_config->reuse_cache = test_case.capture_hidden_states ? test_case.reuse_cache : true;
            query->generate_config->num_return_sequences = num_return_sequences;
            query->generate_config->top_k          = 1;
            query->generate_config->aux_info       = true;
            auto stream                            = make_shared<NormalGenerateStream>(
                query, params.model_config_, params.runtime_config, resource_context, nullptr);
            stream->generate_status_->status = StreamState::RUNNING;
            return stream;
        };
        auto first  = make_stream(test_case.first_max_new_tokens, test_case.first_num_return_sequences);
        auto second = make_stream(test_case.second_max_new_tokens, test_case.second_num_return_sequences);
        if (test_case.first_has_error) {
            first->reportError(ErrorCode::INVALID_PARAMS, "original request error");
        }
        first->setIsContextStream(!test_case.first_is_decode);
        second->setIsContextStream(!test_case.second_is_decode);
        // Preset admission isolates the gather/executor gates. Real Engine
        // makeStream/enqueue admission and publisher lifetime belong to their
        // respective Engine/publisher fixtures, not this model double.
        if (test_case.admit_capture && !test_case.first_is_decode) {
            first->setHiddenStateCaptureReservation(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
        }
        if (test_case.admit_capture && !test_case.second_is_decode) {
            second->setHiddenStateCaptureReservation(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
        }
        if (test_case.fail_forward) {
            EXPECT_THROW((void)executor.process(ScheduleOutput{{first, second}}), std::runtime_error);
        } else {
            ASSERT_TRUE(executor.process(ScheduleOutput{{first, second}}).ok());
        }
        EXPECT_EQ(observed_model->forward_count, 1);
        if (!test_case.expected_capture_hidden_states) {
            EXPECT_FALSE(first->hasHiddenStateCaptureReservation());
            EXPECT_FALSE(second->hasHiddenStateCaptureReservation());
        }
        EXPECT_FALSE(first->hasPendingAsyncBookkeeping());
        EXPECT_FALSE(second->hasPendingAsyncBookkeeping());
        if (test_case.first_has_error) {
            EXPECT_EQ(first->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(first->stopReason(), "original request error");
        }

        if (test_case.fail_forward) {
            EXPECT_FALSE(first->hasOutput());
            EXPECT_FALSE(second->hasOutput());
        } else if (test_case.second_is_decode && !test_case.first_has_error && !test_case.first_is_decode) {
            // Mixed batches still forward for collective alignment, but may not publish success.
            EXPECT_EQ(first->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(second->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(second->stopReason(), kMixedExecutionModeBatchError);
            EXPECT_FALSE(first->hasOutput());
            EXPECT_FALSE(second->hasOutput());
        } else if (second->generateConfig()->requiresHiddenStateCaptureAdmission()
                   && !test_case.expected_capture_hidden_states) {
            EXPECT_EQ(second->statusInfo().code(), ErrorCode::EXECUTION_EXCEPTION);
            EXPECT_EQ(second->stopReason(), "required hidden-state capture was disabled by the gathered batch");
            EXPECT_FALSE(second->hasOutput());
            EXPECT_FALSE(second->hasHiddenStateCaptureReservation());
            if (!test_case.first_has_error && first->generateConfig()->requiresHiddenStateCaptureAdmission()) {
                EXPECT_EQ(first->statusInfo().code(), ErrorCode::EXECUTION_EXCEPTION);
                EXPECT_FALSE(first->hasOutput());
            }
        } else {
            ASSERT_FALSE(second->hasError());
            auto output = second->nextOutput();
            ASSERT_TRUE(output.ok());
            ASSERT_EQ(output.value().generate_outputs.size(), static_cast<size_t>(second->maxBatchSize()));
            for (const auto& generate_output : output.value().generate_outputs) {
                EXPECT_TRUE(generate_output.finished);
            }
            EXPECT_EQ(second->outputTokenLen(), test_case.second_max_new_tokens);
            EXPECT_EQ(second->seqLength(), 2 + test_case.second_max_new_tokens);
            if (test_case.expected_prefill_only) {
                EXPECT_EQ(output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
                EXPECT_EQ(second->generationPrefillCudaGraphStatus(), GenerationPrefillCudaGraphStatus::REPLAYED);
            }
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, RpcCancelAfterSchedulePreservesReservedCaptureRows) {
    // Use the token value as a deterministic one-column hidden state. Split the packed result by
    // the model's actual IDs and lengths, not by the order or lengths expected by the test.
    struct CaptureModel: ModelBase {
        std::map<int64_t, torch::Tensor> payloads;
        GptModelOutputs forward(const GptModelInputs& inputs) override {
            EXPECT_TRUE(inputs.skip_lm_head);
            EXPECT_TRUE(inputs.capture_hidden_states);
            if (inputs.capture_hidden_states) {
                auto ids = toVec<int64_t>(inputs.request_id);
                auto lengths = toVec<int64_t>(inputs.input_lengths.to(torch::kInt64));
                auto rows = inputs.combo_tokens.cpu().reshape({-1, 1}).split_with_sizes(lengths);
                EXPECT_EQ(ids.size(), rows.size());
                for (size_t i = 0; i < ids.size(); ++i) {
                    EXPECT_TRUE(payloads.emplace(ids[i], rows.at(i)).second);
                }
            }
            return {};
        }
    };

    auto params = makeExecutorParams(0);
    params.model_config_.hidden_state_capture_layer_ids = {0};
    params.runtime_config.max_generate_batch_size = 2;
    params.runtime_config.fifo_scheduler_config.max_batch_tokens_size = 16;
    params.pd_sep_config.role_type = RoleType::PDFUSION;
    ResourceContext context;
    context.cache_manager = std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(1, 16, 2, DataType::TYPE_FP16));
    ASSERT_TRUE(context.cache_manager->init());
    NormalExecutor executor(params, context.cache_manager);
    auto model = std::make_unique<CaptureModel>();
    auto* captured = model.get();
    executor.setModel(std::move(model));

    std::vector<int> releases(2, 0);
    {
        FIFOScheduler scheduler(params.runtime_config, params.model_config_, params.pd_sep_config,
                                params.parallelism_config, context.cache_manager);
        auto admit = [&](int id, std::vector<int32_t> tokens) {
            auto query = std::make_shared<GenerateInput>();
            query->request_id = id;
            query->input_ids = hostIntBuffer(tokens);
            query->generate_config = std::make_shared<GenerateConfig>();
            query->generate_config->max_new_tokens = 0;
            query->generate_config->capture_hidden_states = true;
            query->generate_config->reuse_cache = false;
            auto stream = std::make_shared<NormalGenerateStream>(
                query, params.model_config_, params.runtime_config, context, nullptr);
            EXPECT_TRUE(stream->isHiddenStateCaptureCandidate());
            stream->setHiddenStateCaptureReservation(std::make_shared<HiddenStateCaptureReservation>(
                [&, id]() noexcept { ++releases[id]; }));
            return stream;
        };
        auto cancelled = admit(0, {11});
        auto healthy = admit(1, {21, 22, 23});
        ASSERT_TRUE(scheduler.enqueue(cancelled).ok());
        ASSERT_TRUE(scheduler.enqueue(healthy).ok());
        auto scheduled = scheduler.schedule();
        ASSERT_TRUE(scheduled.ok());
        ASSERT_EQ(scheduled->streams, (std::list<GenerateStreamPtr>{cancelled, healthy}));
        cancelled->reportError(ErrorCode::CANCELLED, "RPC cancelled");
        EXPECT_FALSE(cancelled->isHiddenStateCaptureCandidate());
        ASSERT_TRUE(cancelled->hasHiddenStateCaptureReservation());

        ASSERT_TRUE(executor.process(*scheduled).ok());
        ASSERT_EQ(captured->payloads.size(), 2u);
        EXPECT_EQ(toVec<int32_t>(captured->payloads.at(0)), (std::vector<int32_t>{11}));
        EXPECT_EQ(toVec<int32_t>(captured->payloads.at(1)), (std::vector<int32_t>{21, 22, 23}));
        EXPECT_FALSE(cancelled->hasOutput());
        auto failed = cancelled->nextOutput(1);
        ASSERT_FALSE(failed.ok());
        EXPECT_EQ(failed.status().code(), ErrorCode::CANCELLED);
        auto output = healthy->nextOutput(1);
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs.size(), 1u);
        EXPECT_TRUE(output.value().generate_outputs[0].finished);
        EXPECT_EQ(output.value().generate_outputs[0].output_ids.numel(), 0);
        EXPECT_EQ(releases, (std::vector<int>{0, 0}));
        auto reaped = scheduler.schedule();
        ASSERT_TRUE(reaped.ok());
        EXPECT_TRUE(reaped->streams.empty());
        EXPECT_FALSE(healthy->hasError());
    }
    EXPECT_EQ(releases, (std::vector<int>{1, 1}));
}

TEST_F(NormalBatchStreamProcessorTest, CaptureBatchCancellationCountsOnlyLiveReservations) {
    ScopedServingMetrics serving_metrics;
    struct Case {
        int admitted;
        bool owner;
        bool warmup;
        bool configured;
    };
    for (const auto& test_case : {Case{2, true, false, true}, Case{1, true, false, true},
                                 Case{0, true, false, true}, Case{2, false, false, true},
                                 Case{2, true, true, true}, Case{2, true, false, false}}) {
        SCOPED_TRACE(::testing::Message() << "admitted=" << test_case.admitted << " owner=" << test_case.owner
                                         << " warmup=" << test_case.warmup << " configured=" << test_case.configured);
        auto params = makeExecutorParams(0);
        params.model_config_.hidden_state_capture_layer_ids = test_case.configured ? std::vector<int64_t>{0} :
                                                                                   std::vector<int64_t>{};
        auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
        NormalBatchStreamProcessor processor(params.model_config_, params.pd_sep_config,
                                              params.profiling_debug_logging_config, CacheConfig(), test_case.warmup,
                                              0, test_case.owner ? reporter : nullptr);
        ResourceContext resource_context;
        int cancellations = 0;
        std::list<GenerateStreamPtr> streams;
        for (int i = 0; i < 3; ++i) {
            auto query = std::make_shared<GenerateInput>();
            query->request_id = i + 1;
            query->input_ids = hostIntBuffer({1, 2});
            query->generate_config = std::make_shared<GenerateConfig>();
            query->generate_config->max_new_tokens = 1;
            query->generate_config->capture_hidden_states = true;
            query->generate_config->reuse_cache = false;
            auto stream = std::make_shared<NormalGenerateStream>(
                query, params.model_config_, params.runtime_config, resource_context, nullptr);
            stream->generate_status_->status = StreamState::RUNNING;
            if (i < test_case.admitted) {
                stream->setHiddenStateCaptureReservation(
                    std::make_shared<HiddenStateCaptureReservation>([&cancellations]() noexcept { ++cancellations; }));
            }
            streams.push_back(std::move(stream));
        }
        auto* metrics = reporter->getMetricsGroup<RtpLLMHiddenStateCaptureMetrics>();
        const int expected = test_case.owner && !test_case.warmup && test_case.configured ? test_case.admitted : 0;
        TensorHolder holder;
        for (int attempt = 0; attempt < 2; ++attempt) {
            auto input = processor.gatherModelInput(StreamGroups(streams), holder);
            ASSERT_TRUE(input.ok());
            EXPECT_FALSE(input->capture_hidden_states);
            EXPECT_EQ(captureMetricValue(reporter, metrics->batch_cancelled_requests_metric), attempt == 0 ? expected : 0);
            EXPECT_EQ(captureMetricValue(reporter, metrics->admission_rejected_qps_metric), 0);
            EXPECT_EQ(captureMetricValue(reporter, metrics->eligibility_skip_qps_metric), 0);
            EXPECT_EQ(cancellations, test_case.admitted);
            for (const auto& stream : streams) {
                EXPECT_FALSE(stream->hasHiddenStateCaptureReservation());
                EXPECT_FALSE(stream->hasError());
            }
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, CaptureMetricsReportAdmissionReasonsAndZeroQuota) {
    ScopedServingMetrics serving_metrics;
    using Collector = RtpLLMHiddenStateCaptureMetricsCollector;
    auto reporter = std::make_shared<kmonitor::MetricsReporter>("", "", kmonitor::MetricsTags{});
    auto* metrics = reporter->getMetricsGroup<RtpLLMHiddenStateCaptureMetrics>();
    for (auto reason : {Collector::SkipReason::CAPACITY, Collector::SkipReason::CONFIG, Collector::SkipReason::UNAVAILABLE}) {
        Collector collector;
        collector.admission_rejected_qps = true;
        collector.skip_reason = reason;
        reporter->report<RtpLLMHiddenStateCaptureMetrics, Collector>(nullptr, &collector);
        EXPECT_EQ(captureMetricValue(reporter, metrics->admission_rejected_qps_metric), 1);
        EXPECT_EQ(captureMetricValue(reporter, metrics->skip_capacity_qps_metric), reason == Collector::SkipReason::CAPACITY);
        EXPECT_EQ(captureMetricValue(reporter, metrics->skip_config_qps_metric), reason == Collector::SkipReason::CONFIG);
        EXPECT_EQ(captureMetricValue(reporter, metrics->skip_unavailable_qps_metric), reason == Collector::SkipReason::UNAVAILABLE);
        EXPECT_EQ(captureMetricValue(reporter, metrics->eligibility_skip_qps_metric), 0);
    }
    for (int64_t occupied : {int64_t{2}, int64_t{0}}) {
        Collector collector;
        collector.has_quota = true;
        collector.quota_samples = occupied;
        collector.quota_bytes = occupied * 1024;
        collector.quota_tokens = occupied * 16;
        reporter->report<RtpLLMHiddenStateCaptureMetrics, Collector>(nullptr, &collector);
        EXPECT_EQ(metrics->quota_samples_metric->GetMetricType(), kmonitor::MetricType::GAUGE);
        EXPECT_EQ(captureMetricValue(reporter, metrics->quota_samples_metric, true), occupied);
        EXPECT_EQ(captureMetricValue(reporter, metrics->quota_bytes_metric, true), occupied * 1024);
        EXPECT_EQ(captureMetricValue(reporter, metrics->quota_tokens_metric, true), occupied * 16);
        EXPECT_EQ(captureMetricValue(reporter, metrics->admission_rejected_qps_metric), 0);
    }
}

TEST_P(OutputDispatchTest, CaptureFailureIsAttributedPerRequestInMixedOptInBatch) {
    auto params = makeExecutorParams(GetParam());
    NormalBatchStreamProcessor processor(params.model_config_,
                                          params.pd_sep_config,
                                          params.profiling_debug_logging_config,
                                          CacheConfig(),
                                          false,
                                          GetParam());
    auto required = makeLogprobsStream(params.model_config_, 0, false);
    auto bare = makeLogprobsStream(params.model_config_, 0, false);
    required->generateConfig()->capture_hidden_states = true;
    required->setHiddenStateCaptureReservation(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
    bare->setHiddenStateCaptureReservation(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
    const std::list<GenerateStreamPtr> streams{bare, required};
    StreamGroups groups(streams);
    NormalExecutor::reportHiddenStateCaptureError(streams, {ErrorCode::EXECUTION_EXCEPTION, "current capture failed"});
    ASSERT_TRUE(processor.dispatchPrefillOnly(groups).ok());
    auto failed = required->nextOutput();
    ASSERT_FALSE(failed.ok());
    EXPECT_EQ(failed.status().code(), ErrorCode::EXECUTION_EXCEPTION);
    EXPECT_FALSE(required->hasOutput());
    EXPECT_FALSE(required->hasHiddenStateCaptureReservation());
    EXPECT_TRUE(bare->hasHiddenStateCaptureReservation());
    auto output = bare->nextOutput();
    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs.size(), 1);
    EXPECT_TRUE(output.value().generate_outputs[0].finished);
    EXPECT_EQ(output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
}

struct CaptureOutcomeCase {
    const char* name;
    int         max_new_tokens;
    bool        explicit_capture;
    const char* error;
    bool        existing_error = false;
    bool        fatal          = false;
};

class NormalCaptureOutcomeTest:
    public NormalBatchStreamProcessorTest,
    public testing::WithParamInterface<std::tuple<int, CaptureOutcomeCase>> {};

TEST_P(NormalCaptureOutcomeTest, CurrentForwardOutcomeDoesNotPublishFalseSuccess) {
    class CaptureModel: public ModelBase {
    public:
        GptModelOutputs forward(const GptModelInputs& inputs) override {
            EXPECT_EQ(inputs.capture_hidden_states, expected_capture);
            if (on_forward) {
                on_forward();
            }
            if (fatal) {
                throw std::runtime_error("fatal model failure");
            }
            GptModelOutputs output;
            output.hidden_state_capture_error = error;
            if (!inputs.skip_lm_head) {
                output.logits = torch::zeros({inputs.lm_output_indexes.size(0), 128},
                                             torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
            }
            return output;
        }
        ErrorInfo             error;
        bool                  expected_capture = false;
        bool                  fatal = false;
        std::function<void()> on_forward;
    };

    const auto& test_case = std::get<1>(GetParam());
    auto params = makeExecutorParams(std::get<0>(GetParam()));
    params.model_config_.hidden_state_capture_layer_ids = {0};
    NormalExecutor executor(params, nullptr);
    executor.setBatchProcessor(std::make_unique<NormalBatchStreamProcessor>(params.model_config_,
                                                                            params.pd_sep_config,
                                                                            params.profiling_debug_logging_config,
                                                                            CacheConfig(),
                                                                            false,
                                                                            std::get<0>(GetParam())));
    auto model = std::make_unique<CaptureModel>();
    auto* observed_model = model.get();
    if (test_case.error[0]) {
        model->error = {ErrorCode::EXECUTION_EXCEPTION, test_case.error};
    }
    model->expected_capture = test_case.explicit_capture || test_case.max_new_tokens == 0;
    model->fatal = test_case.fatal;
    executor.setModel(std::move(model));

    auto make_stream = [&] {
        auto stream = makeLogprobsStream(params.model_config_, test_case.max_new_tokens, false);
        stream->generateConfig()->capture_hidden_states = test_case.explicit_capture;
        stream->generateConfig()->reuse_cache = false;
        stream->generateConfig()->top_k = 1;
        return stream;
    };
    auto stream = make_stream();
    auto cancellation_count = std::make_shared<int>(0);
    stream->setHiddenStateCaptureReservation(
        std::make_shared<HiddenStateCaptureReservation>([cancellation_count]() noexcept { ++*cancellation_count; }));
    if (test_case.existing_error) {
        observed_model->on_forward = [stream] {
            stream->reportError(ErrorCode::INVALID_PARAMS, "original request error");
        };
    }
    if (test_case.fatal) {
        EXPECT_THROW((void)executor.process(ScheduleOutput{{stream}}), std::runtime_error);
        EXPECT_FALSE(stream->hasOutput());
        stream->cancelHiddenStateCapture();
        return;
    }
    ASSERT_TRUE(executor.process(ScheduleOutput{{stream}}).ok());
    const bool required_failure = test_case.explicit_capture && test_case.max_new_tokens == 0 && test_case.error[0];
    auto output = stream->nextOutput();
    if (test_case.existing_error || required_failure) {
        ASSERT_FALSE(output.ok());
        EXPECT_EQ(output.status().code(),
                  test_case.existing_error ? ErrorCode::INVALID_PARAMS : ErrorCode::EXECUTION_EXCEPTION);
        EXPECT_EQ(output.status().ToString(), test_case.existing_error ? "original request error" : test_case.error);
        EXPECT_NE(output.status().code(), ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE);
        EXPECT_FALSE(stream->hasOutput());
        EXPECT_EQ(stream->hasHiddenStateCaptureReservation(), test_case.existing_error);
        EXPECT_EQ(*cancellation_count, test_case.existing_error ? 0 : 1);
    } else {
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs.size(), 1);
        EXPECT_TRUE(output.value().generate_outputs[0].finished);
        EXPECT_EQ(stream->outputTokenLen(), test_case.max_new_tokens);
    }
    stream->cancelHiddenStateCapture();

    // Reuse the executor, but a new forward with no error must not inherit the old outcome.
    observed_model->error = ErrorInfo{};
    observed_model->on_forward = {};
    auto next = make_stream();
    next->setHiddenStateCaptureReservation(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
    ASSERT_TRUE(executor.process(ScheduleOutput{{next}}).ok());
    EXPECT_TRUE(next->nextOutput().ok());
    EXPECT_FALSE(next->hasError());
}

INSTANTIATE_TEST_SUITE_P(
    CaptureSemantics,
    NormalCaptureOutcomeTest,
    testing::Combine(testing::Values(0, 2),
                     testing::Values(CaptureOutcomeCase{"HookFailure", 0, true, "capture hook failed"},
                                     CaptureOutcomeCase{"BareZeroToken", 0, false, "capture hook failed"},
                                     CaptureOutcomeCase{"ExplicitGeneration", 1, true, "capture pack failed"},
                                     CaptureOutcomeCase{"OrdinaryGeneration", 1, false, ""},
                                     CaptureOutcomeCase{"ExistingError", 0, true, "capture hook failed", true},
                                     CaptureOutcomeCase{"CaptureSuccess", 0, true, ""},
                                     CaptureOutcomeCase{"FatalRethrown", 0, true, "", false, true})),
    [](const testing::TestParamInfo<NormalCaptureOutcomeTest::ParamType>& info) {
        return std::string(std::get<1>(info.param).name) + "Workers" + std::to_string(std::get<0>(info.param));
    });

TEST_F(NormalBatchStreamProcessorTest, testZeroDispatchWorkerCount) {
    NormalOutputDispatcher default_dispatcher;
    EXPECT_EQ(default_dispatcher.thread_pool_, nullptr);
    NormalOutputDispatcher zero_worker_dispatcher({}, 0);
    EXPECT_EQ(zero_worker_dispatcher.thread_pool_, nullptr);
}

TEST_F(NormalBatchStreamProcessorTest, testNegativeDispatchWorkerCountIsRejected) {
    EXPECT_THROW(NormalOutputDispatcher({}, -1), std::invalid_argument);
}

TEST_F(NormalBatchStreamProcessorTest, testWarmUpWithoutCacheManager) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len      = 2048;
    model_config.vocab_size       = 2048;
    model_config.input_vocab_size = 2048;
    model_config.num_layers       = 1;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    RuntimeConfig               runtime_config;

    auto query             = make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({1, 2, 3});
    query->generate_config = make_shared<GenerateConfig>();
    GenerateStreamPtr stream =
        make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;
    StreamGroups stream_groups({stream});

    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         true);

    EXPECT_EQ(processor.model_input_gatherer_config_.kv_cache_group_nums, 0);
    EXPECT_TRUE(processor.model_input_gatherer_config_.kv_cache_group_types.empty());
    ASSERT_EQ(stream->kvCache().groupNums(), 1);
    EXPECT_EQ(stream->kvCache().cacheResource().groupTags(), (std::vector<std::string>{"__warmup__"}));
    TensorHolder holder;
    auto         model_input = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(model_input.ok());
    EXPECT_FALSE(model_input->skip_lm_head);
    EXPECT_FALSE(model_input->capture_hidden_states);
    EXPECT_FALSE(model_input->kv_cache_block_id.defined());
    EXPECT_FALSE(model_input->kv_cache_kernel_block_id.defined());
}

TEST_F(NormalBatchStreamProcessorTest, PrefillRetainsHostMetadataWithDeviceInputEnabled) {
    const char* previous = std::getenv("RTP_LLM_DEVICE_INPUT");
    struct RestoreDeviceInputEnv {
        std::optional<std::string> previous;
        ~RestoreDeviceInputEnv() {
            if (previous.has_value()) {
                setenv("RTP_LLM_DEVICE_INPUT", previous->c_str(), 1);
            } else {
                unsetenv("RTP_LLM_DEVICE_INPUT");
            }
        }
    } restore{previous ? std::optional<std::string>(previous) : std::nullopt};
    setenv("RTP_LLM_DEVICE_INPUT", "1", 1);

    ModelConfig model_config;
    model_config.max_seq_len      = 128;
    model_config.vocab_size       = 128;
    model_config.input_vocab_size = 128;
    model_config.num_layers       = 1;
    CacheConfig cache_config;
    initFullCacheConfig(cache_config, 1);
    rtp_llm::test::setGroupBlockLayout(cache_config, {"default"}, {64}, {4096}, {256});

    enum class BatchKind {
        PREFILL,
        DECODE,
        MIXED
    };
    for (const auto kind : {BatchKind::PREFILL, BatchKind::DECODE, BatchKind::MIXED}) {
        const bool prefill_only = kind == BatchKind::PREFILL;
        auto       make_stream  = [&](std::vector<int32_t> tokens, int reuse, std::vector<int> blocks, bool context) {
            auto query             = std::make_shared<GenerateInput>();
            query->input_ids       = hostIntBuffer(std::move(tokens));
            query->generate_config = std::make_shared<GenerateConfig>();
            auto stream            = std::make_shared<NormalGenerateStream>(
                query, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
            BatchKVCacheResource cache;
            cache.resetBatchSize(1);
            cache.initGroups(cache_config);
            cache.setBatchBlocks(0, "default", blocks);
            stream->setKVCache(cache);
            stream->setReuseLength(reuse);
            stream->setIsContextStream(context);
            stream->generate_status_->status = StreamState::RUNNING;
            return stream;
        };
        auto short_stream = make_stream({1, 2, 3}, 0, {1, 2}, prefill_only);
        auto long_stream =
            make_stream({4, 5, 6, 7, 8, 9}, kind == BatchKind::DECODE ? 0 : 2, {3, 4}, kind != BatchKind::DECODE);
        // Supply mixed streams in context/decode order. The packed model input
        // must still put decode first and keep token/cache rows aligned.
        StreamGroups groups(kind == BatchKind::MIXED ? std::list<GenerateStreamPtr>{long_stream, short_stream} :
                                                       std::list<GenerateStreamPtr>{short_stream, long_stream});
        NormalBatchStreamProcessor processor(
            model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, cache_config, false);
        TensorHolder holder;
        auto         inputs = processor.gatherModelInput(groups, holder);
        ASSERT_TRUE(inputs.ok());
        for (const auto* tensor : {&inputs->combo_tokens,
                                   &inputs->input_lengths,
                                   &inputs->prefix_lengths,
                                   &inputs->sequence_lengths,
                                   &inputs->kv_cache_block_id,
                                   &inputs->kv_cache_kernel_block_id,
                                   &inputs->lm_output_indexes}) {
            ASSERT_TRUE(tensor->defined());
            EXPECT_EQ(tensor->is_cuda(), !prefill_only);
            if (prefill_only && tensor->numel() > 0) {
                EXPECT_TRUE(tensor->is_pinned());
            }
        }
        if (prefill_only) {
            EXPECT_EQ(toVec<int32_t>(inputs->combo_tokens), (std::vector<int32_t>{1, 2, 3, 6, 7, 8, 9}));
            EXPECT_EQ(toVec<int32_t>(inputs->input_lengths), (std::vector<int32_t>{3, 4}));
            EXPECT_EQ(toVec<int32_t>(inputs->prefix_lengths), (std::vector<int32_t>{0, 2}));
            EXPECT_EQ(toVec<int32_t>(inputs->lm_output_indexes), (std::vector<int32_t>{2, 6}));
            EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id), (std::vector<int32_t>{1, 2, 3, 4}));
        } else if (kind == BatchKind::MIXED) {
            EXPECT_EQ(toVec<int32_t>(inputs->combo_tokens.cpu()), (std::vector<int32_t>{3, 6, 7, 8, 9}));
            EXPECT_EQ(toVec<int32_t>(inputs->input_lengths.cpu()), (std::vector<int32_t>{3, 4}));
            EXPECT_EQ(toVec<int32_t>(inputs->sequence_lengths.cpu()), (std::vector<int32_t>{2}));
            EXPECT_EQ(toVec<int32_t>(inputs->prefix_lengths.cpu()), (std::vector<int32_t>{2}));
            EXPECT_EQ(toVec<int32_t>(inputs->lm_output_indexes.cpu()), (std::vector<int32_t>{0, 4}));
            EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id.cpu()), (std::vector<int32_t>{1, 2, 3, 4}));
            EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id.cpu()), (std::vector<int32_t>{1, 2, 3, 4}));
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, testSpeculativeReserveStepFormula) {
    SpeculativeExecutionConfig config;
    config.type = SP_TYPE_NONE;
    EXPECT_EQ(config.speculativeReserveStep(), 0);

    config.type              = SP_TYPE_MTP;
    config.gen_num_per_cycle = 3;
    EXPECT_EQ(config.speculativeReserveStep(), 4);

    config.type              = SP_TYPE_DSPARK;
    config.gen_num_per_cycle = 3;
    EXPECT_EQ(config.speculativeReserveStep(), 9);

    config.type              = SP_TYPE_MTP;
    config.gen_num_per_cycle = std::numeric_limits<int64_t>::max();
    EXPECT_ANY_THROW((void)config.speculativeReserveStep());

    config.type              = SP_TYPE_DSPARK;
    config.gen_num_per_cycle = static_cast<int64_t>(std::numeric_limits<int>::max()) / 3 + 1;
    EXPECT_ANY_THROW((void)config.speculativeReserveStep());
}

TEST_P(OutputDispatchTest, testExecutorPassesFinalGraphWidthOnlyWithLayout) {
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    };

    ModelConfig model;
    model.num_layers                          = 1;
    model.max_seq_len                         = 64;
    model.vocab_size                          = 16;
    model.hidden_size                         = 4;
    model.attn_config.head_num                = 1;
    model.attn_config.kv_head_num             = 1;
    model.attn_config.size_per_head           = 4;
    model.attn_config.tokens_per_block        = 8;
    model.attn_config.kernel_tokens_per_block = 8;

    CacheConfig cache_config = makeMhaCacheConfig(
        /*layer_num=*/1,
        /*block_num=*/4,
        /*local_head_num_kv=*/1,
        /*size_per_head=*/1,
        /*tokens_per_block=*/8,
        rtp_llm::DataType::TYPE_INT8);
    auto manager = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(manager->init());

    auto params                                         = makeExecutorParams(GetParam());
    params.model_config_                                = model;
    params.model_config_.hidden_state_capture_layer_ids = {0};
    params.pd_sep_config.role_type                      = RoleType::PREFILL;
    params.py_model                                     = py::none();
    params.hw_kernel_config.enable_cuda_graph           = true;
    params.sp_config.type                               = SP_TYPE_MTP;
    params.sp_config.gen_num_per_cycle                  = 1;

    struct CapturedParamsModel: ModelBase {
        GptModelOutputs forward(const GptModelInputs&) override {
            return {};
        }
    };

    int64_t              captured_width      = -1;
    bool                 captured_has_layout = false;
    std::vector<int64_t> captured_layer_ids;
    NormalExecutor::test_model_factory = [&](const GptModelInitParams& init_params) {
        captured_width      = init_params.kernel_block_table_width;
        captured_has_layout = init_params.kv_cache_layer_layout.has_value();
        captured_layer_ids  = init_params.hidden_state_capture_layer_ids;
        EXPECT_EQ(init_params.hidden_state_capture_dtype, params.model_config_.hidden_state_capture_dtype);
        return std::make_unique<CapturedParamsModel>();
    };
    FactoryResetGuard factory_reset_guard;

    {
        NormalExecutor executor(params, manager, false, false, 0, nullptr, nullptr);
        EXPECT_EQ(captured_width, 9);
        EXPECT_TRUE(captured_has_layout);
        EXPECT_EQ(captured_layer_ids, (std::vector<int64_t>{0}));
    }

    // The real bound is 11 blocks; an unrelated 1 + gamma fake candidate
    // would inflate this NormalExecutor capture to 17 blocks.
    params.sp_config.gen_num_per_cycle = 16;
    {
        NormalExecutor executor(params, manager, false, false, 0);
        EXPECT_EQ(captured_width, 11);
        EXPECT_TRUE(captured_has_layout);
        EXPECT_EQ(captured_layer_ids, (std::vector<int64_t>{0}));
    }

    {
        NormalExecutor executor(params, nullptr, false, false, 0, nullptr, nullptr);
        EXPECT_EQ(captured_width, 0);
        EXPECT_FALSE(captured_has_layout);
        EXPECT_EQ(captured_layer_ids, (std::vector<int64_t>{0}));
    }

    for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION, RoleType::DECODE}) {
        for (const bool warm_up : {false, true}) {
            for (const bool is_propose : {false, true}) {
                SCOPED_TRACE(testing::Message() << "role=" << static_cast<int>(role) << " warm_up=" << warm_up
                                                << " is_propose=" << is_propose);
                params.pd_sep_config.role_type = role;
                // A cacheless draft exercises policy selection without manufacturing an MTP layout.
                NormalExecutor executor(params, is_propose ? nullptr : manager, warm_up, is_propose);
                EXPECT_EQ(captured_width, is_propose ? 0 : 11);
                EXPECT_EQ(captured_has_layout, !is_propose);
                const bool capture = !warm_up && !is_propose && role != RoleType::DECODE;
                EXPECT_EQ(captured_layer_ids, capture ? std::vector<int64_t>{0} : std::vector<int64_t>{});
            }
        }
    }
}

class NormalBatchStreamProcessorPrefillOnlyTest:
    public NormalBatchStreamProcessorTest,
    public testing::WithParamInterface<std::tuple<int, std::optional<GenerationPrefillCudaGraphStatus>>> {};

TEST_P(NormalBatchStreamProcessorPrefillOnlyTest, prefillOnlySkipsLmHeadAndDispatchesOneEmptyOutput) {
    class RecordingGenerateStream: public NormalGenerateStream {
    public:
        using NormalGenerateStream::NormalGenerateStream;

        void updateOutput(const StreamUpdateInfo& update_info) override {
            update_infos.push_back(update_info);
            NormalGenerateStream::updateOutput(update_info);
        }

        std::vector<StreamUpdateInfo> update_infos;
    };

    const auto&     requested_status = std::get<1>(GetParam());
    const auto      graph_status     = requested_status.value_or(GenerationPrefillCudaGraphStatus::NOT_REQUESTED);
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len      = 128;
    model_config.vocab_size       = 128;
    model_config.input_vocab_size = 128;
    model_config.num_layers       = 1;
    RuntimeConfig               runtime_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;

    auto make_stream = [&](std::vector<int32_t> tokens) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = hostIntBuffer(std::move(tokens));
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 0;
        query->generate_config->aux_info       = true;
        auto stream =
            make_shared<RecordingGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };

    auto                                                                           stream1  = make_stream({1, 2});
    auto                                                                           stream2  = make_stream({3, 4, 5});
    const std::vector<std::pair<std::shared_ptr<RecordingGenerateStream>, size_t>> expected = {
        {stream1, stream1->seqLength()}, {stream2, stream2->seqLength()}};
    StreamGroups               stream_groups({stream1, stream2});
    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         true,
                                         std::get<0>(GetParam()));

    TensorHolder holder;
    auto         model_input = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(model_input.ok());
    EXPECT_TRUE(model_input->skip_lm_head);
    EXPECT_FALSE(model_input->capture_hidden_states);
    EXPECT_EQ(model_input->combo_tokens.numel(), 5);

    for (int i = 0; i < 2; ++i) {
        if (requested_status.has_value()) {
            ASSERT_TRUE(processor.dispatchPrefillOnly(stream_groups, *requested_status).ok());
        } else {
            ASSERT_TRUE(processor.dispatchPrefillOnly(stream_groups).ok());
        }
    }
    for (const auto& [stream, input_length] : expected) {
        ASSERT_EQ(stream->update_infos.size(), 1);
        const auto& update_info = stream->update_infos.front();
        EXPECT_EQ(update_info.generation_prefill_cuda_graph_status, graph_status);
        EXPECT_EQ(update_info.num_new_tokens, 0);
        EXPECT_EQ(update_info.new_tokens.sizes(), (torch::IntArrayRef{1, 0}));
        EXPECT_FALSE(update_info.update_remote_generate);
        EXPECT_FALSE(update_info.force_update_info);
        EXPECT_FALSE(update_info.prompt_logits.has_value());
        EXPECT_FALSE(update_info.error_info.has_value());

        auto output = stream->nextOutput();
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs.size(), 1);
        EXPECT_TRUE(output.value().generate_outputs[0].finished);
        EXPECT_EQ(output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
        EXPECT_EQ(output.value().generate_outputs[0].aux_info.generation_prefill_cuda_graph_status,
                  generationPrefillCudaGraphStatusString(graph_status));
        EXPECT_EQ(stream->generationPrefillCudaGraphStatus(), graph_status);
        EXPECT_EQ(stream->seqLength(), input_length);
        EXPECT_FALSE(stream->hasOutput());

        auto finished = stream->nextOutput();
        ASSERT_FALSE(finished.ok());
        EXPECT_EQ(finished.status().code(), ErrorCode::FINISHED);
    }
}

INSTANTIATE_TEST_SUITE_P(
    GenerationPrefillCudaGraphStatus,
    NormalBatchStreamProcessorPrefillOnlyTest,
    testing::Combine(
        testing::Values(0, 2),
        testing::Values(std::optional<GenerationPrefillCudaGraphStatus>{},
                        std::make_optional(GenerationPrefillCudaGraphStatus::NOT_REQUESTED),
                        std::make_optional(GenerationPrefillCudaGraphStatus::REPLAYED),
                        std::make_optional(GenerationPrefillCudaGraphStatus::CAPTURE_UNAVAILABLE),
                        std::make_optional(GenerationPrefillCudaGraphStatus::GRAPH_INPUT_SHAPE_MISMATCH))));

TEST_F(NormalBatchStreamProcessorTest, gatherExecutionModesPreserveFlagsAndErrors) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len      = 128;
    model_config.vocab_size       = 128;
    model_config.input_vocab_size = 128;
    model_config.num_layers       = 1;
    RuntimeConfig               runtime_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;

    auto make_stream = [&](std::vector<int32_t> tokens, int max_new_tokens) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = hostIntBuffer(std::move(tokens));
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };

    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         true);

    struct StreamMode {
        bool context;
        int  max_new_tokens;
    };
    struct TestCase {
        const char*             name;
        std::vector<StreamMode> modes;
        bool                    prefill_only;
        bool                    mixed;
        bool                    existing_error = false;
    };
    const std::vector<TestCase> cases = {
        {"empty", {}, false, false},
        {"decode-generation", {{false, 1}, {false, 2}}, false, false},
        {"context-generation", {{true, 1}, {true, 2}}, false, false},
        {"context-prefill-only", {{true, 0}, {true, 0}}, true, false},
        {"decode-prefill-only", {{false, 0}}, true, false},
        {"both-containers-generation", {{true, 1}, {false, 1}}, false, false},
        {"both-containers-prefill-only", {{true, 0}, {false, 0}}, true, false},
        {"context-mixed-prefill-first", {{true, 0}, {true, 1}}, true, true},
        {"context-mixed-generation-first", {{true, 1}, {true, 0}}, false, true},
        {"decode-mixed-prefill-first", {{false, 0}, {false, 1}}, true, true},
        {"decode-mixed-generation-first", {{false, 1}, {false, 0}}, false, true},

        {"cross-container-context-prefill-first", {{true, 0}, {false, 1}}, false, true},

        {"cross-container-context-generation-first", {{true, 1}, {false, 0}}, true, true},
        {"mixed-context-behind-generation-decode", {{false, 1}, {true, 1}, {true, 0}}, false, true},
        {"mixed-decode-ahead-of-generation-context", {{true, 1}, {false, 1}, {false, 0}}, false, true},
        {"existing-error-does-not-define-mode", {{true, 0}, {true, 1}}, false, false, true},
        {"existing-error-in-cross-container-batch", {{true, 0}, {false, 1}}, false, false, true},
        {"existing-error-before-mixed-context", {{false, 1}, {true, 0}, {true, 1}}, true, true, true},
        {"existing-error-in-homogeneous-batch", {{true, 1}, {false, 1}}, false, false, true},
    };
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        std::list<GenerateStreamPtr> streams;
        int64_t                      expected_tokens = 0;
        for (const auto& mode : test_case.modes) {
            auto stream = make_stream({1, 2}, mode.max_new_tokens);
            stream->setIsContextStream(mode.context);
            streams.push_back(stream);
            expected_tokens += mode.context ? 2 : 1;
        }
        if (test_case.existing_error) {
            streams.front()->reportError(ErrorCode::EXECUTION_EXCEPTION, "existing request error");
        }
        StreamGroups stream_groups(streams);
        TensorHolder holder;
        auto         model_input = processor.gatherModelInput(stream_groups, holder);
        // Mixed batches still reach TP sync; skip_lm_head follows the execution mode
        // derived from schedulable (non-errored) streams. This warmup fixture has no
        // eligible hidden-state capture configuration.
        ASSERT_TRUE(model_input.ok());
        EXPECT_EQ(model_input->combo_tokens.numel(), expected_tokens);
        EXPECT_EQ(model_input->skip_lm_head, test_case.prefill_only);
        EXPECT_FALSE(model_input->capture_hidden_states);
        for (const auto& stream : streams) {
            if (test_case.existing_error && stream == streams.front()) {
                EXPECT_EQ(stream->statusInfo().code(), ErrorCode::EXECUTION_EXCEPTION);
                EXPECT_EQ(stream->stopReason(), "existing request error");
            } else if (test_case.mixed) {
                EXPECT_TRUE(stream->hasError());
                EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
                EXPECT_EQ(stream->stopReason(), kMixedExecutionModeBatchError);
            } else {
                EXPECT_FALSE(stream->hasError());
            }
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, testCacheKeyWidthIndependentOfBlockTable) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 2048;
    model_config.vocab_size  = 2048;
    model_config.num_layers  = 1;

    PDSepConfig pd_sep_config;
    pd_sep_config.role_type = RoleType::PREFILL;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    RuntimeConfig runtime_config;

    auto query                                   = make_shared<GenerateInput>();
    query->input_ids                             = hostIntBuffer({1, 2, 3});
    query->generate_config                       = make_shared<GenerateConfig>();
    query->generate_config->num_return_sequences = 2;
    GenerateStreamPtr stream =
        make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);

    BatchKVCacheResource resource;
    resource.resetBatchSize(2);
    resource.initGroups(cache_config);
    resource.setBatchBlocks(0, "default", {1, 2});
    resource.setBatchBlocks(1, "default", {3, 4});
    resource.setBatchCacheKeys(0, CacheKeysType{101, 102, 103});
    resource.setBatchCacheKeys(1, CacheKeysType{201, 202, 203, 204, 205});
    stream->setKVCache(resource);
    stream->generate_status_->status = StreamState::RUNNING;

    StreamGroups stream_groups({stream});
    EXPECT_EQ(stream_groups.curBlocksNum(), 2);
    EXPECT_EQ(stream_groups.maxCacheKeysNum(), 5);

    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    TensorHolder               holder;
    auto                       merge_input_status = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(merge_input_status.ok());
    EXPECT_TRUE(merge_input_status.value().pd_separation);
    const auto& cache_keys = merge_input_status.value().cache_keys;
    ASSERT_TRUE(cache_keys.defined());
    EXPECT_EQ(cache_keys.size(0), 2);
    EXPECT_EQ(cache_keys.size(1), 5);
    EXPECT_EQ(toVec<int64_t>(cache_keys), (std::vector<int64_t>{101, 102, 103, 0, 0, 201, 202, 203, 204, 205}));
}

TEST_F(NormalBatchStreamProcessorTest, testModelKernelPageIgnoresLargerStatePool) {
    for (const bool state_first : {false, true}) {
        SCOPED_TRACE(state_first);
        ModelConfig model_config;
        model_config.num_layers = 2;
        CacheConfig cache_config;
        cache_config.seq_size_per_block    = 256;
        auto attention                     = std::make_shared<MHAKVCacheSpec>("attention", 256, 128, 1);
        auto state                         = std::make_shared<FixedStateCacheSpec>("state", 512, 512, 1);
        if (state_first) {
            test::setGroupedSpecs(cache_config,
                                  {state, attention},
                                  /*layer_num=*/2,
                                  {{0}, {1}},
                                  {CacheGroupType::SWA, CacheGroupType::FULL},
                                  {"state", "attention"});
        } else {
            test::setGroupedSpecs(cache_config,
                                  {attention, state},
                                  /*layer_num=*/2,
                                  {{1}, {0}},
                                  {CacheGroupType::FULL, CacheGroupType::SWA},
                                  {"attention", "state"});
        }

        EXPECT_EQ(cache_config.group("attention").kernelSeqSizePerBlock(), 128u);
        EXPECT_EQ(cache_config.group("state").kernelSeqSizePerBlock(), 512u);
        NormalBatchStreamProcessor processor(model_config,
                                             PDSepConfig{},
                                             ProfilingDebugLoggingConfig{},
                                             cache_config,
                                             /*module_id=*/0,
                                             true);
        EXPECT_EQ(processor.model_input_gatherer_config_.seq_size_per_block, 256u);
        EXPECT_EQ(processor.model_input_gatherer_config_.kernel_seq_size_per_block, 0u);
        EXPECT_EQ(processor.model_input_gatherer_config_.kernel_blocks_per_kv_block, 2u);

        const auto topology = cache_config.topologyPtr(kMainCacheModuleId);
        EXPECT_EQ(CudaGraphRunner::captureKernelBlockTableWidth(*topology, 513, 0), 6);
        EXPECT_EQ(CudaGraphRunner::captureKernelBlockTableWidth(*topology, 1), 2);
    }
}

TEST_F(NormalBatchStreamProcessorTest, testCacheMetadataWithoutBlockCapacity) {
    NormalModelInputGathererConfig config;
    config.kv_cache_group_nums  = 2;
    config.kv_cache_group_tags  = {"swa", "full"};
    config.kv_cache_group_types = {CacheGroupType::SWA, CacheGroupType::FULL};
    StreamGroups             groups(std::list<GenerateStreamPtr>{});
    TensorHolder             holder;
    NormalModelInputGatherer gatherer(config);
    auto                     inputs = gatherer.gather(groups, holder);
    ASSERT_TRUE(inputs.ok());
    EXPECT_EQ(inputs->kv_cache_group_tags, config.kv_cache_group_tags);
    EXPECT_EQ(
        toVec<int32_t>(inputs->kv_cache_group_types),
        (std::vector<int32_t>{static_cast<int32_t>(CacheGroupType::SWA), static_cast<int32_t>(CacheGroupType::FULL)}));
    EXPECT_FALSE(inputs->kv_cache_block_id.defined());
    EXPECT_FALSE(inputs->kv_cache_kernel_block_id.defined());
    auto kernel = gatherer.gatherKvCacheKernelBlockId(groups, {"full", "swa"}, holder);
    ASSERT_TRUE(kernel.ok());
    EXPECT_FALSE(kernel->defined());

    for (const auto& tags : std::vector<std::vector<std::string>>{{}, {"full"}, {"full", "full"}, {"full", ""}}) {
        auto invalid_config                = config;
        invalid_config.kv_cache_group_tags = tags;
        NormalModelInputGatherer invalid(invalid_config);
        EXPECT_ANY_THROW((void)invalid.gather(groups, holder));
    }
    config.kv_cache_group_types.pop_back();
    NormalModelInputGatherer invalid_types(config);
    EXPECT_ANY_THROW((void)invalid_types.gather(groups, holder));
}

TEST_F(NormalBatchStreamProcessorTest, testDistinctKernelPagesRemainGroupLocal) {
    for (const bool reversed : {false, true}) {
        ModelConfig model;
        model.num_layers = 1;
        CacheConfig config;
        config.seq_size_per_block    = 256;  // tokens/cache-key block
        auto first                   = std::make_shared<MHAKVCacheSpec>("first", 256, 64, 1);
        auto second                  = std::make_shared<MHAKVCacheSpec>("second", 512, 128, 1);
        test::setGroupedSpecs(config,
                              reversed ? std::vector<KVCacheSpecPtr>{second, first} :
                                         std::vector<KVCacheSpecPtr>{first, second},
                              /*layer_num=*/1,
                              {{0}, {0}},
                              {CacheGroupType::FULL, CacheGroupType::FULL});
        NormalBatchStreamProcessor processor(model,
                                             PDSepConfig{},
                                             ProfilingDebugLoggingConfig{},
                                             config,
                                             /*module_id=*/0,
                                             true);
        EXPECT_EQ(processor.model_input_gatherer_config_.kernel_seq_size_per_block, 0u);
        EXPECT_EQ(config.mainTopology().groupForLayer(0, "first").kernelSeqSizePerBlock(), 64u);
        EXPECT_EQ(config.mainTopology().groupForLayer(0, "second").kernelSeqSizePerBlock(), 128u);

        const auto topology = config.topologyPtr(kMainCacheModuleId);
        EXPECT_EQ(CudaGraphRunner::captureKernelBlockTableWidth(*topology, 513, 0), 12);
        EXPECT_EQ(CudaGraphRunner::captureKernelBlockTableWidth(*topology, 1), 4);
    }
}

TEST_F(NormalBatchStreamProcessorTest, testSingleGroupGraphUsesSpecGeometry) {
    CacheConfig config;
    config.seq_size_per_block    = 256;  // tokens/cache-key block
    auto spec                    = std::make_shared<MHAKVCacheSpec>("attention", 512, 64, 1);
    test::setGroupedSpecs(config,
                          {spec},
                          /*layer_num=*/1,
                          {{0}},
                          {CacheGroupType::FULL});

    const auto topology = config.topologyPtr(kMainCacheModuleId);
    EXPECT_EQ(CudaGraphRunner::captureKernelBlockTableWidth(*topology, 513, 0), 16);
    EXPECT_EQ(CudaGraphRunner::captureKernelBlockTableWidth(*topology, 1), 8);
    config.seq_size_per_block = 384;  // Cache-key granularity does not determine graph table width.
    EXPECT_EQ(CudaGraphRunner::captureKernelBlockTableWidth(*topology, 513, 0), 16);
}

TEST_F(NormalBatchStreamProcessorTest, testMixedGroupBlockWidthsGatherCompleteRows) {
    for (const int full_bpk : {4, 128}) {
        for (const bool full_first : {false, true}) {
            SCOPED_TRACE("full_bpk=" + std::to_string(full_bpk) + " full_first=" + std::to_string(full_first));
            ModelConfig model_config;
            model_config.max_seq_len = 2048;
            model_config.vocab_size  = 2048;
            model_config.num_layers  = 2;
            CacheConfig cache_config;
            auto full                          = std::make_shared<MHAKVCacheSpec>("full", 128, 128 / full_bpk, 1);
            auto swa                           = std::make_shared<MHAKVCacheSpec>("swa", 128, 128, 1);
            // Topology and payload tags are canonical for either input order.
            const int full_gid     = 0;
            const int swa_gid      = 1;
            if (full_first) {
                test::setGroupedSpecs(cache_config,
                                      {full, swa},
                                      /*layer_num=*/2,
                                      {{0}, {1}},
                                      {CacheGroupType::FULL, CacheGroupType::SWA},
                                      {"full", "swa"});
            } else {
                test::setGroupedSpecs(cache_config,
                                      {swa, full},
                                      /*layer_num=*/2,
                                      {{1}, {0}},
                                      {CacheGroupType::SWA, CacheGroupType::FULL},
                                      {"swa", "full"});
            }
            CacheConfig resource_config;
            if (full_first) {
                test::setGroupedSpecs(resource_config,
                                      {swa, full},
                                      /*layer_num=*/2,
                                      {{1}, {0}},
                                      {CacheGroupType::SWA, CacheGroupType::FULL});
            } else {
                test::setGroupedSpecs(resource_config,
                                      {full, swa},
                                      /*layer_num=*/2,
                                      {{0}, {1}},
                                      {CacheGroupType::FULL, CacheGroupType::SWA});
            }
            ResourceContext              resource_context;
            RuntimeConfig                runtime_config;
            std::list<GenerateStreamPtr> streams;
            for (int batch = 0; batch < 2; ++batch) {
                auto query             = std::make_shared<GenerateInput>();
                query->input_ids       = hostIntBuffer({1, 2, 3});
                query->generate_config = std::make_shared<GenerateConfig>();
                auto stream            = std::make_shared<NormalGenerateStream>(
                    query, model_config, runtime_config, resource_context, nullptr);
                BatchKVCacheResource resource;
                resource.resetBatchSize(1);
                resource.initGroups(resource_config);
                resource.mutableBlockIds(0, "full").assign({10 + batch * 2, NULL_BLOCK_IDX, 11 + batch * 2});
                resource.mutableBlockIds(0, "swa").assign({20 + batch, 30 + batch, 40 + batch, 50 + batch, 60 + batch});
                stream->setKVCache(resource);
                stream->streamCacheResource().block_update_mapping_ = {{"swa", 20 + batch, 30 + batch},
                                                                       {"full", 10 + batch * 2, 40 + batch}};
                stream->generate_status_->status                    = StreamState::RUNNING;
                streams.push_back(stream);
            }
            StreamGroups               groups(streams);
            NormalBatchStreamProcessor processor(model_config,
                                                 PDSepConfig{},
                                                 ProfilingDebugLoggingConfig{},
                                                 cache_config,
                                                 /*module_id=*/0,
                                                 false);
            NormalModelInputGatherer   gatherer(processor.model_input_gatherer_config_);
            TensorHolder               holder;
            const auto&                payload_tags = processor.model_input_gatherer_config_.kv_cache_group_tags;
            auto                       device_table = gatherer.gatherKvCacheKernelBlockId(groups, payload_tags, holder);
            ASSERT_TRUE(device_table.ok());
            auto inputs = processor.gatherModelInput(groups, holder);
            ASSERT_TRUE(inputs.ok());
            EXPECT_EQ(inputs->kv_cache_group_tags, payload_tags);
            EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_update_mapping),
                      (std::vector<int32_t>{swa_gid, 20, 30, full_gid, 10, 40, swa_gid, 21, 31, full_gid, 12, 41}));
            ASSERT_EQ(inputs->kv_cache_block_id.size(2), 5);
            ASSERT_EQ(inputs->kv_cache_kernel_block_id.size(2), 3 * full_bpk);
            EXPECT_EQ(toVec<int32_t>(*device_table), toVec<int32_t>(inputs->kv_cache_kernel_block_id));
            for (int batch = 0; batch < 2; ++batch) {
                std::vector<int32_t> expected_full(3 * full_bpk, NULL_BLOCK_IDX);
                std::iota(expected_full.begin(), expected_full.begin() + full_bpk, (10 + batch * 2) * full_bpk);
                std::iota(expected_full.begin() + 2 * full_bpk, expected_full.end(), (11 + batch * 2) * full_bpk);
                EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[full_gid][batch]), expected_full);
                std::vector<int32_t> expected_swa(3 * full_bpk, 0);
                for (int index = 0; index < 5; ++index) {
                    expected_swa[index] = 20 + 10 * index + batch;
                }
                EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[swa_gid][batch]), expected_swa);
                EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[full_gid][batch]),
                          (std::vector<int32_t>{10 + batch * 2, NULL_BLOCK_IDX, 11 + batch * 2, 0, 0}));
                EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[swa_gid][batch]),
                          (std::vector<int32_t>{20 + batch, 30 + batch, 40 + batch, 50 + batch, 60 + batch}));
            }
            const std::vector<std::string> reversed_tags(payload_tags.rbegin(), payload_tags.rend());
            auto reversed_table = processor.gatherKvCacheKernelBlockId(groups, reversed_tags, holder);
            ASSERT_TRUE(reversed_table.ok());
            EXPECT_EQ(toVec<int32_t>((*reversed_table)[0]), toVec<int32_t>(inputs->kv_cache_kernel_block_id[1]));
            EXPECT_EQ(toVec<int32_t>((*reversed_table)[1]), toVec<int32_t>(inputs->kv_cache_kernel_block_id[0]));
            EXPECT_ANY_THROW((void)gatherer.gatherKvCacheKernelBlockId(groups, {"full", "unknown"}, holder));
            EXPECT_ANY_THROW((void)gatherer.gatherKvCacheKernelBlockId(groups, {"full", "full"}, holder));
            EXPECT_ANY_THROW((void)gatherer.gatherKvCacheKernelBlockId(groups, {"full", ""}, holder));
            EXPECT_ANY_THROW((void)gatherer.gatherKvCacheKernelBlockId(groups, {"full"}, holder));
            auto undersized_config                       = processor.model_input_gatherer_config_;
            undersized_config.kernel_blocks_per_kv_block = 1;
            NormalModelInputGatherer undersized(undersized_config);
            auto                     independent = undersized.gatherKvCacheKernelBlockId(groups, payload_tags, holder);
            ASSERT_TRUE(independent.ok());
            EXPECT_EQ(toVec<int32_t>(*independent), toVec<int32_t>(*device_table));
            auto independent_inputs = undersized.gather(groups, holder);
            ASSERT_TRUE(independent_inputs.ok());
            EXPECT_EQ(toVec<int32_t>(independent_inputs->kv_cache_kernel_block_id), toVec<int32_t>(*device_table));

            // Published shapes, including padding, own the steady stream's widths.
            // Its empty host resource must never be traversed by either gather path.
            auto steady = streams.front();
            steady->setIsContextStream(false);
            GenerateStream::MtpAsyncDeviceState state;
            state.next_seq_len_upper_bound   = 3;
            const auto cuda_i32              = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
            state.next_kv_cache_block_id_gpu = torch::arange(14, cuda_i32).reshape({2, 1, 7});
            state.next_kv_cache_kernel_block_id_gpu =
                torch::arange(2 * (3 * full_bpk + 3), cuda_i32).reshape({2, 1, 3 * full_bpk + 3});
            steady->setMtpAsyncDeviceState(state);
            steady->setKVCache(BatchKVCacheResource{});
            StreamGroups snapshot_groups(streams);
            auto         snapshot_inputs = gatherer.gather(snapshot_groups, holder);
            ASSERT_TRUE(snapshot_inputs.ok());
            EXPECT_EQ(snapshot_groups.curBlocksNum(), 7u);
            EXPECT_EQ(snapshot_inputs->kv_cache_block_id.size(2), 7);
            EXPECT_EQ(snapshot_inputs->kv_cache_kernel_block_id.size(2), 3 * full_bpk + 3);
            EXPECT_EQ(toVec<int32_t>(snapshot_inputs->kv_cache_block_id[full_gid][1]),
                      (std::vector<int32_t>{12, NULL_BLOCK_IDX, 13, 0, 0, 0, 0}));
            EXPECT_ANY_THROW((void)gatherer.gatherKvCacheKernelBlockId(snapshot_groups, reversed_tags, holder));
            auto snapshot_kernel = gatherer.gatherKvCacheKernelBlockId(snapshot_groups, payload_tags, holder);
            ASSERT_TRUE(snapshot_kernel.ok());
            EXPECT_EQ(toVec<int32_t>((*snapshot_kernel)[0][0]),
                      toVec<int32_t>(state.next_kv_cache_kernel_block_id_gpu[0][0]));
            EXPECT_EQ(toVec<int32_t>((*snapshot_kernel)[1][0]),
                      toVec<int32_t>(state.next_kv_cache_kernel_block_id_gpu[1][0]));
            for (int row = 0; row < 2; ++row) {
                EXPECT_EQ(toVec<int32_t>((*snapshot_kernel)[row][1]),
                          toVec<int32_t>(snapshot_inputs->kv_cache_kernel_block_id[row][1]));
            }
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, testMtpSnapshotUsesMainThenDraftGroupOrder) {
    ModelConfig model;
    model.num_layers  = 1;
    model.vocab_size  = 16;
    model.max_seq_len = 128;

    CacheConfig main;
    CacheConfig draft;
    auto alpha = std::make_shared<MHAKVCacheSpec>("alpha", 8, 4, 1);
    auto beta  = std::make_shared<MHAKVCacheSpec>("beta", 8, 2, 1);
    test::setGroupedSpecs(main, {beta}, 1, {{0}}, {CacheGroupType::FULL}, {"beta"});
    test::setGroupedSpecs(draft, {alpha}, 1, {{0}}, {CacheGroupType::FULL}, {"alpha"});
    const auto config = ::rtp_llm::test::createCacheConfigWithModules(main, {main.topologyPtr(0), draft.topologyPtr(0)});

    auto query             = std::make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({1, 2, 3});
    query->generate_config = std::make_shared<GenerateConfig>();
    auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, ResourceContext{}, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;
    stream->setIsContextStream(false);

    const auto                          cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GenerateStream::MtpAsyncDeviceState state;
    state.next_seq_len_upper_bound          = 3;
    state.next_kv_cache_block_id_gpu        = torch::tensor({{{200, 201}}, {{100, 101}}}, cuda_i32);
    state.next_kv_cache_kernel_block_id_gpu = torch::tensor({{{220, 221, 222}}, {{120, 121, 122}}}, cuda_i32);
    stream->setMtpAsyncDeviceState(state);

    StreamGroups               groups({stream});
    NormalBatchStreamProcessor processor(model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, config, 0, false);
    NormalModelInputGatherer   gatherer(processor.model_input_gatherer_config_);
    TensorHolder               holder;

    auto in_order = gatherer.gatherKvCacheKernelBlockId(groups, {"beta", "alpha"}, holder);
    ASSERT_TRUE(in_order.ok());
    ASSERT_EQ(in_order->size(0), 2);
    EXPECT_EQ(toVec<int32_t>((*in_order)[0][0]), (std::vector<int32_t>{220, 221, 222}));
    EXPECT_EQ(toVec<int32_t>((*in_order)[1][0]), (std::vector<int32_t>{120, 121, 122}));

    EXPECT_ANY_THROW((void)gatherer.gatherKvCacheKernelBlockId(groups, {"alpha", "beta"}, holder));

    auto inputs = gatherer.gather(groups, holder);
    ASSERT_TRUE(inputs.ok());
    EXPECT_EQ(inputs->kv_cache_group_tags, (std::vector<std::string>{"beta", "alpha"}));
    ASSERT_EQ(inputs->kv_cache_block_id.size(0), 2);
    ASSERT_EQ(inputs->kv_cache_kernel_block_id.size(0), 2);

    state.next_kv_cache_block_id_gpu        = state.next_kv_cache_block_id_gpu.narrow(0, 0, 1);
    state.next_kv_cache_kernel_block_id_gpu = state.next_kv_cache_kernel_block_id_gpu.narrow(0, 0, 1);
    stream->setMtpAsyncDeviceState(state);
    EXPECT_ANY_THROW((void)gatherer.gatherKvCacheKernelBlockId(StreamGroups({stream}), {"beta", "alpha"}, holder));
}

TEST_F(NormalBatchStreamProcessorTest, testMtpSnapshotFollowsEpochGuardedClear) {
    ModelConfig model;
    model.num_layers  = 1;
    model.vocab_size  = 16;
    model.max_seq_len = 128;

    auto query             = std::make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({1, 2, 3});
    query->generate_config = std::make_shared<GenerateConfig>();
    auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, ResourceContext{}, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;

    const auto cuda_i32   = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    auto       make_state = [&](int marker) {
        GenerateStream::MtpAsyncDeviceState state;
        state.next_kv_cache_block_id_gpu        = torch::full({2, 1, 2}, marker, cuda_i32);
        state.next_kv_cache_kernel_block_id_gpu = torch::full({2, 1, 3}, marker + 1, cuda_i32);
        return state;
    };

    const auto epoch_1 = stream->setMtpAsyncDeviceState(make_state(10));
    const auto epoch_2 = stream->setMtpAsyncDeviceState(make_state(20));
    ASSERT_NE(epoch_1, epoch_2);

    EXPECT_FALSE(stream->clearMtpAsyncDeviceState(epoch_1));
    auto live = stream->getMtpAsyncDeviceState();
    EXPECT_EQ(live.epoch, epoch_2);
    EXPECT_EQ(toVec<int32_t>(live.next_kv_cache_block_id_gpu[0][0]), (std::vector<int32_t>{20, 20}));
    EXPECT_EQ(toVec<int32_t>(live.next_kv_cache_kernel_block_id_gpu[0][0]), (std::vector<int32_t>{21, 21, 21}));

    EXPECT_TRUE(stream->clearMtpAsyncDeviceState(epoch_2));
    auto cleared = stream->getMtpAsyncDeviceState();
    EXPECT_FALSE(cleared.next_kv_cache_block_id_gpu.defined());
    EXPECT_FALSE(cleared.next_kv_cache_kernel_block_id_gpu.defined());

    stream->setMtpAsyncDeviceState(make_state(30));
    const auto epoch_3 = stream->getMtpAsyncDeviceState().epoch;
    stream->clearMtpCacheSnapshot();
    auto snapshot_cleared = stream->getMtpAsyncDeviceState();
    EXPECT_EQ(snapshot_cleared.epoch, epoch_3);
    EXPECT_FALSE(snapshot_cleared.next_kv_cache_block_id_gpu.defined());
    EXPECT_FALSE(snapshot_cleared.next_kv_cache_kernel_block_id_gpu.defined());
}

TEST_F(NormalBatchStreamProcessorTest, testMixedEmptyAndNonEmptyOrdinaryResources) {
    ModelConfig model;
    model.num_layers  = 1;
    model.vocab_size  = 16;
    model.max_seq_len = 128;

    CacheConfig config;
    initFullCacheConfig(config, model.num_layers);

    auto make_stream = [&](BatchKVCacheResource resource) {
        auto query             = std::make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({1, 2, 3});
        query->generate_config = std::make_shared<GenerateConfig>();
        auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, ResourceContext{}, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setKVCache(std::move(resource));
        return stream;
    };

    BatchKVCacheResource empty_resource;
    empty_resource.resetBatchSize(1);

    BatchKVCacheResource full_resource;
    full_resource.resetBatchSize(1);
    full_resource.initGroups(config);
    full_resource.setBatchBlocks(0, "default", {1, 2, 3});

    auto         empty_stream = make_stream(std::move(empty_resource));
    auto         full_stream  = make_stream(std::move(full_resource));
    StreamGroups groups({empty_stream, full_stream});

    NormalBatchStreamProcessor processor(model,
                                         PDSepConfig{},
                                         ProfilingDebugLoggingConfig{},
                                         config,
                                         /*module_id=*/0,
                                         false);
    TensorHolder holder;

    auto kernel_table = processor.gatherKvCacheKernelBlockId(groups, {"default"}, holder);
    ASSERT_TRUE(kernel_table.ok());
    ASSERT_EQ(kernel_table->size(0), 1);
    ASSERT_EQ(kernel_table->size(1), 2);
    ASSERT_EQ(kernel_table->size(2), 3);
    EXPECT_EQ(toVec<int32_t>((*kernel_table)[0][0]), (std::vector<int32_t>{0, 0, 0}));
    EXPECT_EQ(toVec<int32_t>((*kernel_table)[0][1]), (std::vector<int32_t>{1, 2, 3}));

    auto inputs = processor.gatherModelInput(groups, holder);
    ASSERT_TRUE(inputs.ok());
    ASSERT_EQ(inputs->kv_cache_block_id.size(0), 1);
    ASSERT_EQ(inputs->kv_cache_block_id.size(1), 2);
    ASSERT_EQ(inputs->kv_cache_block_id.size(2), 3);
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[0][0]), (std::vector<int32_t>{0, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[0][1]), (std::vector<int32_t>{1, 2, 3}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[0][0]), (std::vector<int32_t>{0, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[0][1]), (std::vector<int32_t>{1, 2, 3}));
}

TEST_F(NormalBatchStreamProcessorTest, testGatherDistinguishesEmptyAndUnknownGroup) {
    ModelConfig model;
    model.num_layers  = 2;
    model.vocab_size  = 16;
    model.max_seq_len = 128;
    auto        full  = std::make_shared<MHAKVCacheSpec>("full", 128, 64, 1);
    auto        swa   = std::make_shared<MHAKVCacheSpec>("swa", 128, 128, 1);
    CacheConfig config;
    test::setGroupedSpecs(config,
                          {full, swa},
                          /*layer_num=*/2,
                          {{0}, {1}},
                          {CacheGroupType::FULL, CacheGroupType::SWA});
    NormalBatchStreamProcessor processor(model,
                                         PDSepConfig{},
                                         ProfilingDebugLoggingConfig{},
                                         config,
                                         /*module_id=*/0,
                                         false);
    auto query             = std::make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({1, 2, 3});
    query->generate_config = std::make_shared<GenerateConfig>();
    auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, ResourceContext{}, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;
    BatchKVCacheResource resource;
    resource.resetBatchSize(1);
    resource.initGroups(config);
    resource.mutableBlockIds(0, "full").assign({7});
    stream->setKVCache(resource);
    StreamGroups groups({stream});
    TensorHolder holder;
    auto         inputs = processor.gatherModelInput(groups, holder);
    ASSERT_TRUE(inputs.ok());
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[1]), (std::vector<int32_t>{0}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[1]), (std::vector<int32_t>{0, 0}));

    auto        unknown = std::make_shared<MHAKVCacheSpec>("unknown", 128, 128, 1);
    CacheConfig wrong_config;
    test::setGroupedSpecs(wrong_config,
                          {full, unknown},
                          /*layer_num=*/2,
                          {{0}, {1}},
                          {CacheGroupType::FULL, CacheGroupType::SWA});
    resource.initGroups(wrong_config);
    resource.mutableBlockIds(0, "full").assign({7});
    stream->setKVCache(resource);
    StreamGroups wrong_groups({stream});
    EXPECT_ANY_THROW((void)processor.gatherModelInput(wrong_groups, holder));
    EXPECT_ANY_THROW((void)processor.gatherKvCacheKernelBlockId(wrong_groups, {"full", "swa"}, holder));
}

TEST_F(NormalBatchStreamProcessorTest, testFullCacheConfigBuildsTaggedMetadataAcrossModules) {
    ModelConfig model;
    model.num_layers  = 1;
    model.vocab_size  = 16;
    model.max_seq_len = 128;

    auto make_module = [](const std::vector<std::pair<std::string, uint32_t>>& groups,
                          const std::vector<CacheGroupType>&                   types,
                          bool                                                 use_opaque) {
        CacheConfig module;
        module.seq_size_per_block        = 256;
        std::vector<KVCacheSpecPtr>   specs;
        std::vector<std::vector<int>> layers_by_group;
        std::vector<std::string>      tags;
        for (const auto& [tag, kernel_seq_size_per_block] : groups) {
            specs.push_back(std::make_shared<MHAKVCacheSpec>(tag, 256, kernel_seq_size_per_block, 1));
            layers_by_group.push_back({0});
            tags.push_back(tag);
        }
        test::setGroupedSpecs(module,
                              specs,
                              /*layer_num=*/1,
                              layers_by_group,
                              types,
                              tags);
        ::rtp_llm::test::setTestModuleAttributes(module, DataType::TYPE_INVALID, false, false, false, use_opaque);
        return module;
    };

    const auto main_module  = make_module({{"main_full", 128}}, {CacheGroupType::FULL}, false);
    const auto draft_module = make_module({{"mtp_full", 32}, {"mtp_swa", 256}}, {CacheGroupType::FULL, CacheGroupType::SWA}, true);
    CacheConfig config = ::rtp_llm::test::createCacheConfigWithModules(
        main_module, {main_module.topologyPtr(0), draft_module.topologyPtr(0)});

    NormalBatchStreamProcessor main_processor(model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, config, 0, false);
    const auto&                main_config = main_processor.model_input_gatherer_config_;
    EXPECT_EQ(main_config.kv_cache_group_nums, 3u);
    EXPECT_EQ(main_config.kv_cache_group_tags, (std::vector<std::string>{"main_full", "mtp_full", "mtp_swa"}));
    EXPECT_EQ(main_config.kv_cache_group_types,
              (std::vector<CacheGroupType>{CacheGroupType::FULL, CacheGroupType::FULL, CacheGroupType::SWA}));
    EXPECT_EQ(main_config.kernel_blocks_per_kv_block, 8u);
    EXPECT_EQ(main_config.seq_size_per_block, 256u);
    EXPECT_EQ(main_config.kernel_seq_size_per_block, 0u);
    EXPECT_FALSE(main_config.use_opaque_kv_cache_store);

    NormalBatchStreamProcessor mtp_processor(model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, config, 1, false);
    EXPECT_EQ(mtp_processor.model_input_gatherer_config_.kv_cache_group_tags, main_config.kv_cache_group_tags);
    EXPECT_TRUE(mtp_processor.model_input_gatherer_config_.use_opaque_kv_cache_store);

    MtpBatchStreamProcessor mtp_batch_processor(
        model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, config, 1, SpeculativeExecutionConfig{}, false);
    EXPECT_EQ(mtp_batch_processor.model_input_gatherer_config_.kv_cache_group_tags, main_config.kv_cache_group_tags);

    NormalBatchStreamProcessor main_only_processor(
        model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, main_module, 0, false);
    EXPECT_EQ(main_only_processor.model_input_gatherer_config_.kv_cache_group_tags,
              (std::vector<std::string>{"main_full"}));
    EXPECT_EQ(main_only_processor.model_input_gatherer_config_.kernel_seq_size_per_block, 128u);
    EXPECT_EQ(main_only_processor.model_input_gatherer_config_.kernel_blocks_per_kv_block, 2u);

    auto query             = std::make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({1, 2, 3});
    query->generate_config = std::make_shared<GenerateConfig>();
    auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, ResourceContext{}, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;
    BatchKVCacheResource resource;
    resource.resetBatchSize(1);
    resource.initGroups(config);
    resource.mutableBlockIds(0, "main_full").assign({10, 11, 12});
    resource.mutableBlockIds(0, "mtp_full").assign({20, 21});
    resource.mutableBlockIds(0, "mtp_swa").assign({30});
    stream->setKVCache(resource);
    StreamGroups groups({stream});
    TensorHolder holder;

    auto inputs = main_processor.gatherModelInput(groups, holder);
    ASSERT_TRUE(inputs.ok());
    EXPECT_EQ(inputs->kv_cache_group_tags, main_config.kv_cache_group_tags);
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_group_types),
              (std::vector<int32_t>{static_cast<int32_t>(CacheGroupType::FULL),
                                    static_cast<int32_t>(CacheGroupType::FULL),
                                    static_cast<int32_t>(CacheGroupType::SWA)}));
    ASSERT_EQ(inputs->kv_cache_block_id.size(0), 3);
    ASSERT_EQ(inputs->kv_cache_block_id.size(1), 1);
    ASSERT_EQ(inputs->kv_cache_block_id.size(2), 3);
    ASSERT_EQ(inputs->kv_cache_kernel_block_id.size(2), 16);
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[0]), (std::vector<int32_t>{10, 11, 12}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[1]), (std::vector<int32_t>{20, 21, 0}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_block_id[2]), (std::vector<int32_t>{30, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[0]),
              (std::vector<int32_t>{20, 21, 22, 23, 24, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}));
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[1]),
              (std::vector<int32_t>{160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175}));
    std::vector<int32_t> expected_swa(16, 0);
    expected_swa.front() = 30;
    EXPECT_EQ(toVec<int32_t>(inputs->kv_cache_kernel_block_id[2]), expected_swa);

    auto reversed = main_processor.gatherKvCacheKernelBlockId(groups, {"mtp_swa", "mtp_full", "main_full"}, holder);
    ASSERT_TRUE(reversed.ok());
    EXPECT_EQ(toVec<int32_t>((*reversed)[0]), toVec<int32_t>(inputs->kv_cache_kernel_block_id[2]));
    EXPECT_EQ(toVec<int32_t>((*reversed)[1]), toVec<int32_t>(inputs->kv_cache_kernel_block_id[1]));
    EXPECT_EQ(toVec<int32_t>((*reversed)[2]), toVec<int32_t>(inputs->kv_cache_kernel_block_id[0]));

    EXPECT_ANY_THROW((void)main_processor.gatherKvCacheKernelBlockId(groups, {"main_full", "mtp_full"}, holder));
    EXPECT_ANY_THROW(
        (void)main_processor.gatherKvCacheKernelBlockId(groups, {"main_full", "mtp_full", "unknown"}, holder));
    EXPECT_ANY_THROW(
        (void)main_processor.gatherKvCacheKernelBlockId(groups, {"main_full", "mtp_full", "mtp_full"}, holder));

    CacheConfig duplicate = config;
    const auto  colliding = make_module({{"main_full", 32}}, {CacheGroupType::FULL}, true);
    EXPECT_ANY_THROW(duplicate.setTopology(1, colliding.mainTopology().groups(), colliding.mainTopology().layers()));
    EXPECT_EQ(duplicate.topologyPtr(1), config.topologyPtr(1));
}

class TestStatefulLogitsProcessor: public BaseLogitsProcessor {
public:
    explicit TestStatefulLogitsProcessor(bool async_device_state): async_device_state_(async_device_state) {}

    std::optional<ErrorInfo> process(const SamplerInputs& inputs, size_t start_idx, size_t finish_idx) override {
        (void)inputs;
        (void)start_idx;
        (void)finish_idx;
        return std::nullopt;
    }

    void updateMultiSeqStatus(const std::vector<int>& src_batch_indices) override {
        (void)src_batch_indices;
    }

    std::optional<ErrorInfo> updateStatus(const torch::Tensor& new_tokens, int32_t num_new_tokens) override {
        (void)new_tokens;
        accepted_token_len_ += num_new_tokens;
        return std::nullopt;
    }

    bool isStateful() const override {
        return true;
    }

    bool supportsNormalAsyncDeviceState() const override {
        return async_device_state_;
    }

    int64_t acceptedTokenLen() const override {
        return accepted_token_len_;
    }

private:
    bool    async_device_state_;
    int64_t accepted_token_len_ = 0;
};

class ChunkedPrefillBatchStreamProcessorTest: public NormalBatchStreamProcessorTest {
protected:
    void SetUp() override {
        DeviceTestBase::SetUp();
        model_config_.max_seq_len             = 2048;
        model_config_.vocab_size              = 2048;
        model_config_.num_layers              = 1;
        model_config_.has_positional_encoding = true;
        initFullCacheConfig(cache_config_, model_config_.num_layers);
        processor_ = make_unique<NormalBatchStreamProcessor>(model_config_,
                                                             PDSepConfig{},
                                                             ProfilingDebugLoggingConfig{},
                                                             cache_config_,
                                                             /*module_id=*/0,
                                                             false);
    }

    GenerateStreamPtr makeRunningStream(const std::vector<int32_t>&     input_ids,
                                        std::shared_ptr<GenerateConfig> generate_config = nullptr) {
        auto query             = make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer(input_ids);
        query->generate_config = generate_config ? generate_config : make_shared<GenerateConfig>();
        auto stream =
            make_shared<NormalGenerateStream>(query, model_config_, RuntimeConfig{}, ResourceContext{}, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    }

    GenerateStreamPtr makeMiddleChunkStream(const std::vector<int32_t>&     input_ids,
                                            std::shared_ptr<GenerateConfig> generate_config = nullptr) {
        auto stream = makeRunningStream(input_ids, generate_config);
        stream->setChunkSize(/*chunk_size=*/8);
        return stream;
    }

    void setKvCacheBlocks(const GenerateStreamPtr& stream, std::vector<int> blocks) {
        BatchKVCacheResource kv_cache;
        kv_cache.resetBatchSize(1);
        kv_cache.initGroups(cache_config_);
        kv_cache.setBatchBlocks(0, "default", blocks);
        stream->setKVCache(kv_cache);
    }

    ModelConfig                            model_config_;
    CacheConfig                            cache_config_;
    unique_ptr<NormalBatchStreamProcessor> processor_;
};

TEST_F(NormalBatchStreamProcessorTest, testBatchTtftCapturedAtOutputUpdate) {
    const auto config    = makeLogprobsModelConfig();
    auto       processor = makeLogprobsProcessor(config);
    // Non-streaming, aux_info disabled: TTFT must not wait for publication.
    auto              first  = makeLogprobsStream(config, 3, false);
    auto              second = makeLogprobsStream(config, 3, false);
    ExecutionRecorder recorder("");
    auto              make_batch = [&] {
        return std::make_shared<RecordedBatch>(
            recorder, ExecutionRecorder::Json{}, std::vector<ExecutionRecorder::Json>(2));
    };
    auto prefill = make_batch();
    auto logits  = torch::zeros({2, 4}, torch::kFloat32);
    ASSERT_TRUE(dispatchLogprobsStep(*processor, {first, second}, logits, {1, 2}, prefill).ok());
    for (const auto& timing : prefill->timings) {
        ASSERT_TRUE(timing.ttft_us.has_value());
    }
    EXPECT_EQ(*prefill->timings[0].ttft_us, first->complete_token_ids_->firstTokenLatencyUs());
    EXPECT_EQ(*prefill->timings[1].ttft_us, second->complete_token_ids_->firstTokenLatencyUs());
    auto decode = make_batch();
    ASSERT_TRUE(dispatchLogprobsStep(*processor, {first, second}, logits, {2, 1}, decode).ok());
    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(decode->timings[i].ttft_us, prefill->timings[i].ttft_us);
    }
}

TEST_F(NormalBatchStreamProcessorTest, testSimpleAssemble) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len                = 2048;
    model_config.vocab_size                 = 2048;
    model_config.num_layers                 = 2;
    model_config.attn_config.kv_cache_dtype = KvCacheDataType::FP8;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    rtp_llm::test::setGroupBlockLayout(
        cache_config, {"default"}, {cache_config.group("default").block_num}, {4096}, {256});

    RuntimeConfig              runtime_config;
    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);

    std::shared_ptr<GenerateInput> query1 = make_shared<GenerateInput>();
    query1->input_ids                     = hostIntBuffer({1, 2});
    query1->generate_config               = make_shared<GenerateConfig>();
    GenerateStreamPtr stream1 =
        make_shared<NormalGenerateStream>(query1, model_config, runtime_config, resource_context, nullptr);
    query1->input_ids = hostIntBuffer({1});
    BatchKVCacheResource addr1;
    addr1.resetBatchSize(1);
    addr1.initGroups(cache_config);
    addr1.setBatchBlocks(0, "default", {1, 2, 3, 4});
    stream1->setKVCache(addr1);
    stream1->setIsContextStream(false);

    std::shared_ptr<GenerateInput> query2 = make_shared<GenerateInput>();
    query2->input_ids                     = hostIntBuffer({1, 2, 3});
    query2->generate_config               = make_shared<GenerateConfig>();
    GenerateStreamPtr stream2 =
        make_shared<NormalGenerateStream>(query2, model_config, runtime_config, resource_context, nullptr);
    query2->input_ids = hostIntBuffer({1, 2});
    BatchKVCacheResource addr2;
    addr2.resetBatchSize(1);
    addr2.initGroups(cache_config);
    addr2.setBatchBlocks(0, "default", {5, 6, 7, 8});
    stream2->setKVCache(addr2);
    stream2->setIsContextStream(false);

    std::shared_ptr<GenerateInput> query3 = make_shared<GenerateInput>();
    query3->input_ids                     = hostIntBuffer({1, 2, 3});
    query3->generate_config               = make_shared<GenerateConfig>();
    GenerateStreamPtr stream3 =
        make_shared<NormalGenerateStream>(query3, model_config, runtime_config, resource_context, nullptr);
    BatchKVCacheResource addr3;
    addr3.resetBatchSize(1);
    addr3.initGroups(cache_config);
    addr3.setBatchBlocks(0, "default", {9, 10});
    stream3->setKVCache(addr3);

    std::shared_ptr<GenerateInput> query4 = make_shared<GenerateInput>();
    query4->input_ids                     = hostIntBuffer({1, 2, 3, 4});
    query4->generate_config               = make_shared<GenerateConfig>();
    GenerateStreamPtr stream4 =
        make_shared<NormalGenerateStream>(query4, model_config, runtime_config, resource_context, nullptr);
    BatchKVCacheResource addr4;
    addr4.resetBatchSize(1);
    addr4.initGroups(cache_config);
    addr4.setBatchBlocks(0, "default", {11, 12, 13, 14});
    stream4->setKVCache(addr4);
    stream4->setReuseLength(1);

    std::list<GenerateStreamPtr> streams;
    streams.emplace_back(stream1);
    streams.emplace_back(stream2);
    streams.emplace_back(stream3);
    streams.emplace_back(stream4);

    for (const auto& stream : streams) {
        stream->generate_status_->status = StreamState::RUNNING;
    }

    {
        StreamGroups stream_groups(streams);
        TensorHolder holder;

        auto merge_input_status = processor.gatherModelInput(stream_groups, holder, true);

        EXPECT_TRUE(merge_input_status.ok());
        auto&       model_input       = merge_input_status.value();
        vector<int> combo_tokens      = {2, 3, 1, 2, 3, 2, 3, 4};
        vector<int> input_lengths     = {1, 2, 3, 3};
        vector<int> sequence_lengths  = {1, 2};
        vector<int> prefix_lengths    = {0, 1};
        vector<int> kv_cache_block_id = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0, 11, 12, 13, 14};
        EXPECT_EQ(combo_tokens, toVec<int>(model_input.combo_tokens));
        EXPECT_EQ(input_lengths, toVec<int>(model_input.input_lengths));
        EXPECT_EQ(sequence_lengths, toVec<int>(model_input.sequence_lengths));
        EXPECT_EQ(prefix_lengths, toVec<int>(model_input.prefix_lengths));
        ASSERT_TRUE(model_input.record_lengths.has_value());
        EXPECT_EQ(model_input.record_lengths->q_tokens, (std::vector<int32_t>{1, 1, 3, 3}));
        EXPECT_EQ(model_input.record_lengths->kv_tokens_before, (std::vector<int32_t>{1, 2, 0, 1}));
        EXPECT_EQ(kv_cache_block_id, toVec<int>(model_input.kv_cache_block_id));
        EXPECT_EQ(model_input.kv_block_stride_bytes, cache_config.mainTopology().groups().front().kvBlockStrideBytes());
        EXPECT_EQ(model_input.kv_scale_stride_bytes, cache_config.mainTopology().groups().front().kvScaleStrideBytes());
        EXPECT_FALSE(model_input.all_input_token_ids.has_value());
        EXPECT_FALSE(model_input.request_is_multimodal.has_value());
    }
    {
        MMModelConfig mm_model_config;
        model_config.mm_model_config                           = mm_model_config;
        profiling_debug_logging_config.enable_model_inputs_log = true;
        stream4->completeTokenIdsPtr()->setSeqLength(3);
        NormalBatchStreamProcessor processor(model_config,
                                             pd_sep_config,
                                             profiling_debug_logging_config,
                                             cache_config,
                                             /*module_id=*/0,
                                             false);

        StreamGroups stream_groups(streams);
        TensorHolder holder;
        auto         merge_input_status = processor.gatherModelInput(stream_groups, holder);
        EXPECT_TRUE(merge_input_status.ok());
        auto& model_input = merge_input_status.value();
        EXPECT_FALSE(model_input.attention_mask.defined());
        ASSERT_TRUE(model_input.all_input_token_ids.has_value());
        ASSERT_EQ(model_input.all_input_token_ids->size(), 2);
        ASSERT_TRUE(model_input.request_is_multimodal.has_value());
        EXPECT_EQ(*model_input.request_is_multimodal, (std::vector<bool>{false, false}));
        EXPECT_EQ(toVec<int>(model_input.all_input_token_ids->at(0)), (vector<int>{1, 2, 3}));
        EXPECT_EQ(toVec<int>(model_input.all_input_token_ids->at(1)), (vector<int>{1, 2, 3, 4}));
        EXPECT_EQ(toVec<int>(model_input.combo_tokens), (vector<int>{2, 3, 1, 2, 3, 2, 3}));
        stream4->completeTokenIds().fill_(99);
        EXPECT_EQ(toVec<int>(model_input.all_input_token_ids->at(1)), (vector<int>{1, 2, 3, 4}));
        EXPECT_FALSE(model_input.record_lengths.has_value());
    }
}

TEST_F(NormalBatchStreamProcessorTest, testRecordedDeviceLengthsUseCpuMirror) {
    autil::EnvGuard device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    const auto      model_config = makeLogprobsModelConfig(128);
    auto            processor    = makeLogprobsProcessor(model_config);
    auto            stream       = makeLogprobsStream(model_config, 8, true);
    stream->setIsContextStream(false);
    stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::tensor({42}, torch::kInt32).to(torch::kCUDA),
        .next_seq_len_gpu      = torch::tensor({4}, torch::kInt32).to(torch::kCUDA),
        .last_real_seq_len     = 3,
        .next_real_seq_len     = 4,
    });
    ASSERT_EQ(stream->seqLength(), 1);  // Async CPU bookkeeping has not caught up.
    StreamGroups groups({stream});
    TensorHolder holder;
    auto         result = processor->gatherModelInput(groups, holder, true);
    ASSERT_TRUE(result.ok()) << result.status();
    ASSERT_TRUE(result->record_lengths.has_value());
    EXPECT_EQ(result->record_lengths->q_tokens, (std::vector<int32_t>{1}));
    EXPECT_EQ(result->record_lengths->kv_tokens_before, (std::vector<int32_t>{3}));
    EXPECT_EQ(result->record_lengths->kv_tokens_before, toVec<int32_t>(result->sequence_lengths));
    auto next_state              = stream->getNormalAsyncDeviceState();
    next_state.next_real_seq_len = 5;
    stream->setNormalAsyncDeviceState(std::move(next_state));
    EXPECT_EQ(result->record_lengths->kv_tokens_before, (std::vector<int32_t>{3}));
}

TEST_F(NormalBatchStreamProcessorTest, testDeviceLengthsAllowMissingCpuMirror) {
    autil::EnvGuard device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    const auto      model_config = makeLogprobsModelConfig(128);
    auto            processor    = makeLogprobsProcessor(model_config);
    auto            stream       = makeLogprobsStream(model_config, 8, true);
    stream->setIsContextStream(false);
    for (int mirror : {-1, 0}) {
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .last_sample_token_gpu = torch::tensor({42}, torch::kInt32).to(torch::kCUDA),
            .next_seq_len_gpu      = torch::tensor({4}, torch::kInt32).to(torch::kCUDA),
            .next_real_seq_len     = mirror,
        });
        for (bool record : {false, true}) {
            StreamGroups groups({stream});
            TensorHolder holder;
            auto         result = processor->gatherModelInput(groups, holder, record);
            ASSERT_TRUE(result.ok()) << result.status();
            EXPECT_EQ(toVec<int32_t>(result->sequence_lengths), (std::vector<int32_t>{3}));
            ASSERT_EQ(result->record_lengths.has_value(), record);
            if (record) {
                EXPECT_EQ(result->record_lengths->q_tokens, (std::vector<int32_t>{1}));
                EXPECT_EQ(result->record_lengths->kv_tokens_before, (std::vector<int32_t>{-1}));
            }
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, testEngramDeviceStatePlanRejectsUnsafeWindowOrPendingKvMapping) {
    ScopedEnvVar device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ModelConfig  model_config;
    model_config.max_seq_len                         = 128;
    model_config.vocab_size                          = 128;
    model_config.attn_config.v41_kv_source_layer_ids = {0};
    NormalBatchStreamProcessor processor(
        model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, 0, false);
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto window   = hostIntBuffer({42, 3, 2, 1}).reshape({1, 4}).to(cuda_i32);

    auto make_stream = [&](const torch::Tensor& engram_window, bool pending_kv_mapping = false) {
        auto query             = std::make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({1, 2, 3});
        query->generate_config = std::make_shared<GenerateConfig>();
        auto stream =
            std::make_shared<NormalGenerateStream>(query, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
        stream->setIsContextStream(false);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .last_sample_token_gpu   = torch::full({1}, 42, cuda_i32),
            .next_seq_len_gpu        = torch::full({1}, 4, cuda_i32),
            .engram_token_window_gpu = engram_window,
            .last_real_seq_len       = 3,
            .next_real_seq_len       = 4,
            .kv_cache_update_pending = pending_kv_mapping,
        });
        return stream;
    };
    auto valid = make_stream(window);
    ASSERT_EQ(processor.prepareDeviceStateInputs({valid}).size(), 1);

    // Engram must be rejected while selecting the batch. Falling back later
    // in gather is too late: StreamGroups has already used device lengths.
    const std::vector<std::pair<const char*, torch::Tensor>> invalid_windows = {
        {"missing", torch::Tensor()},
        {"host", window.cpu()},
        {"wrong_dtype", window.to(torch::kInt64)},
        {"flat", window.reshape({4})},
        {"wrong_rows", window.reshape({4, 1})},
        {"wrong_width", torch::zeros({1, 3}, cuda_i32)},
        {"extra_dimension", window.reshape({1, 1, 4})},
    };
    for (const auto& [name, invalid_window] : invalid_windows) {
        SCOPED_TRACE(name);
        auto invalid = make_stream(invalid_window);
        EXPECT_TRUE(processor.prepareDeviceStateInputs({invalid}).empty());
        // One unsafe peer must invalidate the entire selected snapshot map.
        EXPECT_TRUE(processor.prepareDeviceStateInputs({valid, invalid}).empty());
    }

    auto pending = make_stream(window, true);
    EXPECT_TRUE(processor.prepareDeviceStateInputs({pending}).empty());
    EXPECT_TRUE(processor.prepareDeviceStateInputs({valid, pending}).empty());
}

TEST_F(NormalBatchStreamProcessorTest, testEngramGatherKeepsSelectedDeviceSnapshotAcrossStreams) {
    ScopedEnvVar device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ModelConfig  model_config;
    model_config.max_seq_len                         = 128;
    model_config.vocab_size                          = 128;
    model_config.attn_config.v41_kv_source_layer_ids = {0};
    NormalBatchStreamProcessor processor(
        model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, CacheConfig{}, 0, false);
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto make_stream = [&](int token, int next_seq_len, std::vector<int32_t> window) {
        auto query             = std::make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({1, 2, 3});
        query->generate_config = std::make_shared<GenerateConfig>();
        auto stream =
            std::make_shared<NormalGenerateStream>(query, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
        stream->setIsContextStream(false);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .last_sample_token_gpu   = torch::full({1}, token, cuda_i32),
            .next_seq_len_gpu        = torch::full({1}, next_seq_len, cuda_i32),
            .engram_token_window_gpu = hostIntBuffer(std::move(window)).reshape({1, 4}).to(cuda_i32),
            .last_real_seq_len       = next_seq_len - 1,
            .next_real_seq_len       = next_seq_len,
        });
        return stream;
    };
    auto                         first  = make_stream(42, 4, {42, 3, 2, 1});
    auto                         second = make_stream(43, 5, {43, 42, 3, 2});
    std::list<GenerateStreamPtr> streams{first, second};
    auto                         states = processor.prepareDeviceStateInputs(streams);
    ASSERT_EQ(states.size(), 2);

    // Neither the older host history [1, 2, 3] nor a subsequently published
    // device epoch may replace the selected token/length/Engram tuple.
    first->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu   = torch::full({1}, 99, cuda_i32),
        .next_seq_len_gpu        = torch::full({1}, 9, cuda_i32),
        .engram_token_window_gpu = hostIntBuffer({99, 98, 97, 96}).reshape({1, 4}).to(cuda_i32),
        .last_real_seq_len       = 8,
        .next_real_seq_len       = 9,
    });
    StreamGroups stream_groups(streams, std::move(states));
    EXPECT_EQ(stream_groups.maxSeqLen(), 5);
    EXPECT_EQ(stream_groups.totalDecodeBatchSize(), 2);
    TensorHolder holder;
    auto         inputs = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(inputs.ok());
    EXPECT_EQ(toVec<int32_t>(inputs->combo_tokens), (std::vector<int32_t>{42, 43}));
    EXPECT_EQ(toVec<int32_t>(inputs->sequence_lengths), (std::vector<int32_t>{3, 4}));
    ASSERT_TRUE(inputs->engram_token_windows.defined());
    EXPECT_TRUE(inputs->engram_token_windows.is_cuda());
    EXPECT_EQ(inputs->engram_token_windows.sizes().vec(), (std::vector<int64_t>{2, 4}));
    EXPECT_EQ(toVec<int32_t>(inputs->engram_token_windows), (std::vector<int32_t>{42, 3, 2, 1, 43, 42, 3, 2}));
    // Snapshot gather must leave stream step() to the executor after its join.
    EXPECT_EQ(first->iterCount(), 0);
    EXPECT_EQ(second->iterCount(), 0);
}

TEST_F(NormalBatchStreamProcessorTest, EngramDeviceHistoryAdvancesWithoutHostBookkeeping) {
    ModelConfig model_config;
    model_config.max_seq_len                         = 128;
    model_config.vocab_size                          = 128;
    model_config.attn_config.v41_kv_source_layer_ids = {0};
    auto query                                       = std::make_shared<GenerateInput>();
    query->input_ids                                 = hostIntBuffer({1, 2, 3});
    query->generate_config                           = std::make_shared<GenerateConfig>();
    auto stream =
        std::make_shared<NormalGenerateStream>(query, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
    stream->setIsContextStream(false);
    stream->generate_status_->status = StreamState::RUNNING;
    std::list<GenerateStreamPtr> streams{stream};
    StreamGroups                 stream_groups(streams);
    EngineInitParams             params;
    params.model_config_ = model_config;
    params.py_model      = py::none();
    NormalExecutor executor(params, nullptr, true);
    SamplerOutput  output;
    auto           options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    output.token_ids       = torch::full({1}, 42, options);
    executor.publishNormalDeviceState(stream_groups, output);
    EXPECT_EQ(toVec<int32_t>(stream->getNormalAsyncDeviceState().engram_token_window_gpu),
              (std::vector<int32_t>{42, 3, 2, 1}));
    // Host CompleteTokenIds still ends at three. The second publication must
    // take its history from the previous device state, not repeat that tail.
    output.token_ids = torch::full({1}, 43, options);
    executor.publishNormalDeviceState(stream_groups, output);
    EXPECT_EQ(toVec<int32_t>(stream->getNormalAsyncDeviceState().engram_token_window_gpu),
              (std::vector<int32_t>{43, 42, 3, 2}));
}

TEST_F(NormalBatchStreamProcessorTest, testDeviceStateFastPathWaitsForBlockingLogitsProcessorState) {
    ScopedEnvVar    device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 128;
    model_config.vocab_size  = 128900;
    RuntimeConfig runtime_config;

    std::shared_ptr<GenerateInput> query          = make_shared<GenerateInput>();
    query->input_ids                              = hostIntBuffer({1, 2, 3});
    query->generate_config                        = make_shared<GenerateConfig>();
    query->generate_config->in_think_mode         = true;
    query->generate_config->max_thinking_tokens   = 10;
    query->generate_config->begin_think_token_ids = {128821};
    query->generate_config->end_think_token_ids   = {128822};

    GenerateStreamPtr stream =
        make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->setIsContextStream(false);
    stream->generate_status_->status = StreamState::RUNNING;

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::full({1}, 42, cuda_i32),
        .next_seq_len_gpu      = torch::full({1}, 4, cuda_i32),
        .last_real_seq_len     = 3,
        .next_real_seq_len     = 4,
    });

    std::list<GenerateStreamPtr> streams{stream};
    PDSepConfig                  pd_sep_config;
    ProfilingDebugLoggingConfig  profiling_debug_logging_config;
    CacheConfig                  cache_config;
    NormalBatchStreamProcessor   processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false);

    EXPECT_EQ(processor.prepareDeviceStateInputs(streams).size(), 1);
    stream->sampling_state_.logits_processors.push_back(std::make_shared<TestStatefulLogitsProcessor>(false));
    stream->incPendingAsyncBookkeeping();
    EXPECT_TRUE(processor.prepareDeviceStateInputs(streams).empty());
    stream->decPendingAsyncBookkeepingAndMaybeRelease();
}

TEST_F(NormalBatchStreamProcessorTest, testDeviceStateFastPathAllowsAsyncLogitsProcessorState) {
    ScopedEnvVar    device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 128;
    model_config.vocab_size  = 128900;
    RuntimeConfig runtime_config;

    std::shared_ptr<GenerateInput> query = make_shared<GenerateInput>();
    query->input_ids                     = hostIntBuffer({1, 2, 3});
    query->generate_config               = make_shared<GenerateConfig>();

    GenerateStreamPtr stream =
        make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->setIsContextStream(false);
    stream->generate_status_->status = StreamState::RUNNING;

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::full({1}, 42, cuda_i32),
        .next_seq_len_gpu      = torch::full({1}, 4, cuda_i32),
        .last_real_seq_len     = 3,
        .next_real_seq_len     = 4,
    });
    stream->sampling_state_.logits_processors.push_back(std::make_shared<TestStatefulLogitsProcessor>(true));

    std::list<GenerateStreamPtr> streams{stream};
    PDSepConfig                  pd_sep_config;
    ProfilingDebugLoggingConfig  profiling_debug_logging_config;
    CacheConfig                  cache_config;
    NormalBatchStreamProcessor   processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false);
    stream->incPendingAsyncBookkeeping();
    EXPECT_EQ(processor.prepareDeviceStateInputs(streams).size(), 1);
    stream->decPendingAsyncBookkeepingAndMaybeRelease();
}

TEST_F(NormalBatchStreamProcessorTest, testDeviceStateFastPathRejectsPendingKvCacheMapping) {
    ScopedEnvVar    device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 128;
    model_config.vocab_size  = 128900;
    RuntimeConfig runtime_config;

    auto query             = make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({1, 2, 3});
    query->generate_config = make_shared<GenerateConfig>();
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->setIsContextStream(false);
    stream->generate_status_->status = StreamState::RUNNING;
    const auto cuda_i32              = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::full({1}, 42, cuda_i32),
        .next_seq_len_gpu      = torch::full({1}, 4, cuda_i32),
        .last_real_seq_len     = 3,
        .next_real_seq_len     = 4,
    });

    std::list<GenerateStreamPtr> streams{stream};
    PDSepConfig                  pd_sep_config;
    ProfilingDebugLoggingConfig  profiling_debug_logging_config;
    CacheConfig                  cache_config;
    NormalBatchStreamProcessor   processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false);
    ASSERT_EQ(processor.prepareDeviceStateInputs(streams).size(), 1);

    auto pending_state                    = stream->getNormalAsyncDeviceState();
    pending_state.kv_cache_update_pending = true;
    stream->setNormalAsyncDeviceState(std::move(pending_state));
    EXPECT_TRUE(processor.prepareDeviceStateInputs(streams).empty());
}

TEST_F(NormalBatchStreamProcessorTest, testDeviceStatePlanRejectsIneligibleBatch) {
    enum class InvalidState {
        MISSING_HOST_LENGTH,
        BAD_DTYPE,
        BAD_NUMEL
    };
    struct Case {
        const char*                 name;
        int                         num_beams;
        int                         num_return_sequences;
        std::optional<InvalidState> invalid_state;
    };
    const std::vector<Case> cases = {
        {"beam", 2, 1, std::nullopt},
        {"multiple_return_sequences", 1, 2, std::nullopt},
        {"missing_host_length", 1, 1, InvalidState::MISSING_HOST_LENGTH},
        {"malformed_dtype", 1, 1, InvalidState::BAD_DTYPE},
        {"malformed_numel", 1, 1, InvalidState::BAD_NUMEL},
    };

    ScopedEnvVar    device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 128;
    model_config.vocab_size  = 128900;
    RuntimeConfig               runtime_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false);
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto make_valid_stream = [&] {
        auto query             = make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({1, 2, 3});
        query->generate_config = make_shared<GenerateConfig>();
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->setIsContextStream(false);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .last_sample_token_gpu = torch::full({1}, 42, cuda_i32),
            .next_seq_len_gpu      = torch::full({1}, 4, cuda_i32),
            .last_real_seq_len     = 3,
            .next_real_seq_len     = 4,
        });
        return std::pair{query, stream};
    };

    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        auto [query, stream]                         = make_valid_stream();
        query->generate_config->num_beams            = test_case.num_beams;
        query->generate_config->num_return_sequences = test_case.num_return_sequences;
        if (test_case.invalid_state.has_value()) {
            auto state = stream->getNormalAsyncDeviceState();
            switch (*test_case.invalid_state) {
                case InvalidState::MISSING_HOST_LENGTH:
                    state.next_real_seq_len = -1;
                    break;
                case InvalidState::BAD_DTYPE:
                    state.last_sample_token_gpu =
                        torch::full({1}, 42.0f, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
                    break;
                case InvalidState::BAD_NUMEL:
                    state.next_seq_len_gpu = torch::full({2}, 4, cuda_i32);
                    break;
            }
            stream->setNormalAsyncDeviceState(std::move(state));
        }
        EXPECT_TRUE(processor.prepareDeviceStateInputs({stream}).empty());
    }

    // The selected map is all-or-none. A valid row cannot overlap when a
    // peer has an unsafe mapping state, because StreamGroups must use one
    // coherent source for the entire batch.
    auto [valid_query, valid_stream]     = make_valid_stream();
    auto [invalid_query, invalid_stream] = make_valid_stream();
    (void)valid_query;
    (void)invalid_query;
    auto invalid_state                    = invalid_stream->getNormalAsyncDeviceState();
    invalid_state.kv_cache_update_pending = true;
    invalid_stream->setNormalAsyncDeviceState(std::move(invalid_state));
    EXPECT_TRUE(processor.prepareDeviceStateInputs({valid_stream, invalid_stream}).empty());

    {
        ScopedEnvVar disabled_device_input("RTP_LLM_DEVICE_INPUT", "0");
        EXPECT_TRUE(processor.prepareDeviceStateInputs({valid_stream}).empty());
    }
}

TEST_F(NormalBatchStreamProcessorTest, testDeviceStateFastPathFallsBackWhenPositionSnapshotIsUnavailable) {
    struct PositionIdCase {
        const char*      name;
        PositionIdsStyle position_style;
        bool             has_positional_encoding;
        int              position_id_len_factor;
    };
    // Keep one genuinely ineligible position-id case.  The MRoPE case below
    // has an immutable anchor and a complete normal-device snapshot, so it is
    // deliberately tested as an async-capable decode rather than folded into
    // this conservative fallback check.
    const PositionIdCase cases[] = {{"absolute_position_encoding", PositionIdsStyle::DEFAULT, true, 1}};

    ScopedEnvVar device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        ResourceContext resource_context;
        ModelConfig     model_config;
        model_config.max_seq_len                           = 128;
        model_config.vocab_size                            = 128900;
        model_config.mm_model_config.mm_position_ids_style = test_case.position_style;
        model_config.has_positional_encoding               = test_case.has_positional_encoding;
        model_config.attn_config.rope_config.index_factor  = test_case.position_id_len_factor;
        RuntimeConfig runtime_config;

        auto query             = make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({1, 2, 3});
        query->generate_config = make_shared<GenerateConfig>();
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->setIsContextStream(false);
        stream->generate_status_->status = StreamState::RUNNING;
        const auto cuda_i32              = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .last_sample_token_gpu = torch::full({1}, 42, cuda_i32),
            .next_seq_len_gpu      = torch::full({1}, 4, cuda_i32),
            .last_real_seq_len     = 3,
            .next_real_seq_len     = 4,
        });
        stream->incPendingAsyncBookkeeping();

        std::list<GenerateStreamPtr> streams{stream};

        // This case has a valid device snapshot, but gather still needs
        // host token/length/position state. The pending worker must therefore
        // be joined before processDecodeStreams reads those accessors.
        PDSepConfig                 pd_sep_config;
        ProfilingDebugLoggingConfig profiling_debug_logging_config;
        CacheConfig                 cache_config;
        NormalBatchStreamProcessor  processor(
            model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false);
        EXPECT_TRUE(processor.prepareDeviceStateInputs(streams).empty());
        StreamGroups stream_groups(streams);
        TensorHolder holder;
        auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
        EXPECT_TRUE(model_input_status.ok());
        if (model_input_status.ok()) {
            // The gatherer publishes CPU-derived metadata to CUDA at its final
            // boundary. Check the values, not the output device: host token 3
            // and seq_len 3 differ from the pending device snapshot (42, 4).
            const auto& model_input = model_input_status.value();
            EXPECT_EQ(toVec<int>(model_input.combo_tokens), std::vector<int>({3}));
            EXPECT_EQ(toVec<int>(model_input.sequence_lengths), std::vector<int>({2}));
        }
        stream->decPendingAsyncBookkeepingAndMaybeRelease();
    }
}

TEST_F(NormalBatchStreamProcessorTest, testMropeDeviceSnapshotKeepsDecodeRowsCoherentAcrossStreams) {
    // Host histories are one output step behind (token 3), while the normal
    // device snapshots already describe the next decode rows. The selected
    // plan supplies one epoch to both StreamGroups and gather.
    ScopedEnvVar    device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len                           = 128;
    model_config.vocab_size                            = 128900;
    model_config.mm_model_config.mm_position_ids_style = PositionIdsStyle::MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    RuntimeConfig runtime_config;
    const auto    cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    auto make_stream = [&](int token, int next_seq_len, int next_real_seq_len, const torch::Tensor& anchor) {
        auto query             = make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({1, 2, 3});  // intentionally stale worker-owned history
        query->generate_config = make_shared<GenerateConfig>();
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->setIsContextStream(false);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setContextPositionIds(anchor);
        stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
            .last_sample_token_gpu = torch::full({1}, token, cuda_i32),
            .next_seq_len_gpu      = torch::full({1}, next_seq_len, cuda_i32),
            .last_real_seq_len     = next_real_seq_len - 1,
            .next_real_seq_len     = next_real_seq_len,
        });
        stream->incPendingAsyncBookkeeping();
        return stream;
    };

    // First row is ordinary pure-text MRoPE: context [0, 1, 2], next length
    // 4, therefore position [3, 3, 3].  The second has a nontrivial tail
    // anchor [12, 14, 13]; next length 7 must yield [18, 18, 18], proving the
    // formula uses the immutable anchor and the post-sample length rather
    // than the stale host seqLength()==3.
    auto first = make_stream(42, 4, 4, torch::tensor({0, 0, 0, 1, 1, 1, 2, 2, 2}, torch::kInt32).reshape({3, 3}));
    auto second =
        make_stream(43, 7, 7, torch::tensor({10, 11, 9, 11, 12, 10, 12, 14, 13}, torch::kInt32).reshape({3, 3}));
    std::list<GenerateStreamPtr> streams{first, second};
    PDSepConfig                  pd_sep_config;
    ProfilingDebugLoggingConfig  profiling_debug_logging_config;
    CacheConfig                  cache_config;
    NormalBatchStreamProcessor   processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false);
    auto normal_states = processor.prepareDeviceStateInputs(streams);
    ASSERT_EQ(normal_states.size(), 2);

    // Freeze the selected epoch, then replace the live stream state before
    // groups/gather read it.  Both consumers must keep using the original
    // plan: token 42 / length 4, never this later token 99 / length 9.
    first->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::full({1}, 99, cuda_i32),
        .next_seq_len_gpu      = torch::full({1}, 9, cuda_i32),
        .last_real_seq_len     = 8,
        .next_real_seq_len     = 9,
    });
    // The plan also owns the validated anchor. Replacing the live stream
    // anchor after selection must not pair token 42 with another round's
    // position basis.
    first->setContextPositionIds(
        torch::tensor({100, 100, 100, 101, 101, 101, 102, 102, 102}, torch::kInt32).reshape({3, 3}));
    StreamGroups stream_groups(streams, std::move(normal_states));

    // StreamGroups is constructed before gather.  Its capacity must come
    // from the selected snapshot epoch: host history remains length 3 and
    // the later live state above must not change its capacity.
    EXPECT_EQ(stream_groups.totalDecodeBatchSize(), 2);
    EXPECT_EQ(stream_groups.modelExecuteTokenSize(), 2);
    EXPECT_EQ(stream_groups.maxSeqLen(), 7);
    TensorHolder holder;
    auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(model_input_status.ok());
    const auto& model_input = model_input_status.value();

    // `next_seq_len` is the committed length after the sampled token.  The
    // decode model input uses its zero-based predecessor, so 4 -> 3 and
    // 7 -> 6.  Token and position values must belong to that same snapshot.
    EXPECT_EQ(toVec<int>(model_input.combo_tokens), (std::vector<int>{42, 43}));
    EXPECT_EQ(toVec<int>(model_input.sequence_lengths), (std::vector<int>{3, 6}));
    EXPECT_EQ(toVec<int>(model_input.combo_position_ids), (std::vector<int>{3, 3, 3, 18, 18, 18}));
    // The normal snapshot route is allowed to make only this published
    // position payload device-resident.  The shared ordinary/MTP gather path
    // retains its host layout, because some MTP consumers dereference it.
    EXPECT_TRUE(model_input.combo_position_ids.is_cuda());

    first->decPendingAsyncBookkeepingAndMaybeRelease();
    second->decPendingAsyncBookkeepingAndMaybeRelease();
}

struct ProcessOverlapProbe {
    std::mutex              mutex;
    std::condition_variable cv;
    bool                    forward_entered    = false;
    bool                    sampler_entered    = false;
    bool                    worker_started     = false;
    bool                    release_worker     = false;
    // Deterministic ordering evidence: the release_worker value observed at the
    // FIRST entry into forward/sampler. Wall-clock windows only prove "not yet
    // within N ms"; these flags make a wrong-order regression fail regardless
    // of machine speed.
    bool                    forward_entered_after_release = false;
    bool                    sampler_entered_after_release = false;
    int                     worker_iter_count  = -1;
    int                     sampler_iter_count = -1;
    std::vector<int>        combo_tokens;
    std::vector<int>        sequence_lengths;
    std::vector<int>        combo_position_ids;
};

class SnapshotRecordingModel final: public ModelBase {
public:
    SnapshotRecordingModel(std::shared_ptr<ProcessOverlapProbe> probe, size_t vocab_size):
        probe_(std::move(probe)), vocab_size_(vocab_size) {}

    GptModelOutputs forward(const GptModelInputs& inputs) override {
        {
            std::lock_guard<std::mutex> lock(probe_->mutex);
            probe_->combo_tokens       = toVec<int>(inputs.combo_tokens);
            probe_->sequence_lengths   = toVec<int>(inputs.sequence_lengths);
            probe_->combo_position_ids = toVec<int>(inputs.combo_position_ids);
            if (!probe_->forward_entered) {
                probe_->forward_entered_after_release = probe_->release_worker;
            }
            probe_->forward_entered    = true;
        }
        probe_->cv.notify_all();
        GptModelOutputs outputs;
        const auto      row_count = inputs.lm_output_indexes.defined() ? inputs.lm_output_indexes.numel() : 1;
        outputs.logits            = torch::zeros({std::max<int64_t>(1, row_count), static_cast<int64_t>(vocab_size_)},
                                      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        return outputs;
    }

private:
    std::shared_ptr<ProcessOverlapProbe> probe_;
    size_t                               vocab_size_;
};

class StopAtSamplerProcessor final: public NormalBatchStreamProcessor {
public:
    StopAtSamplerProcessor(const ModelConfig&                   model_config,
                           const PDSepConfig&                   pd_sep_config,
                           const ProfilingDebugLoggingConfig&   profiling_debug_logging_config,
                           const CacheConfig&                   cache_config,
                           std::shared_ptr<ProcessOverlapProbe> probe):
        NormalBatchStreamProcessor(model_config, pd_sep_config, profiling_debug_logging_config, cache_config, 0, false),
        probe_(std::move(probe)) {}

    absl::StatusOr<SamplerInputs> gatherSamplerInput(const StreamGroups& stream_groups,
                                                     const GptModelInputs&,
                                                     const GptModelOutputs&) const override {
        {
            std::lock_guard<std::mutex> lock(probe_->mutex);
            if (!probe_->sampler_entered) {
                probe_->sampler_entered_after_release = probe_->release_worker;
            }
            probe_->sampler_entered    = true;
            probe_->sampler_iter_count = stream_groups.allStreams().empty() ?
                                             -1 :
                                             static_cast<int>(stream_groups.allStreams().front()->iterCount());
        }
        probe_->cv.notify_all();
        // This is a controlled terminal point. It proves process passed the
        // real gather/model-forward path without running a sampler or sending
        // dispatch work that could obscure the previous-worker ordering.
        return absl::AbortedError(kStoppedAtSamplerMarker);
    }

private:
    static constexpr const char*         kStoppedAtSamplerMarker = "test stops after pre-sampler ordering check";
    std::shared_ptr<ProcessOverlapProbe> probe_;
};

static void runWithFreshExecutorFlags(void (*scenario)()) {
    // NormalExecutor caches the async and device-input flags on first use in each process.
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    ASSERT_EXIT(
        {
            scenario();
            std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

static void checkProcessOverlapsMropeSnapshotButJoinsBeforeSampler() {
    // A real previous-worker task is held on NormalExecutor's AsyncRunner.
    // Snapshot decode may reach model forward before release; it still must
    // join at the pre-sampler boundary, where host sampler metadata is read.
    ScopedEnvVar    device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ScopedEnvVar    stream_async_env("RTP_LLM_STREAM_ASYNC", "1");
    ScopedEnvVar    drop_broad_sync_env("RTP_LLM_DROP_BROAD_SYNC", "1");
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len                           = 128;
    model_config.vocab_size                            = 128900;
    model_config.mm_model_config.mm_position_ids_style = PositionIdsStyle::MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    RuntimeConfig runtime_config;

    auto query                             = make_shared<GenerateInput>();
    query->input_ids                       = hostIntBuffer({1, 2, 3});
    query->generate_config                 = make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens = 2;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->setIsContextStream(false);
    stream->generate_status_->status = StreamState::RUNNING;
    stream->setContextPositionIds(torch::tensor({0, 0, 0, 1, 1, 1, 2, 2, 2}, torch::kInt32).reshape({3, 3}));
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::full({1}, 42, cuda_i32),
        .next_seq_len_gpu      = torch::full({1}, 4, cuda_i32),
        .last_real_seq_len     = 3,
        .next_real_seq_len     = 4,
    });
    stream->incPendingAsyncBookkeeping();

    EngineInitParams params;
    params.model_config_ = model_config;
    params.py_model      = py::none();
    NormalExecutor executor(params, nullptr, false);
    auto           probe = std::make_shared<ProcessOverlapProbe>();
    executor.setModel(std::make_unique<SnapshotRecordingModel>(probe, model_config.vocab_size));
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    executor.setBatchProcessor(std::make_unique<StopAtSamplerProcessor>(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, probe));

    executor.dispatch_runner_.launch([&] {
        std::unique_lock<std::mutex> lock(probe->mutex);
        probe->worker_started = true;
        probe->cv.notify_all();
        // Wait until gather/model forward has consumed the selected snapshot.
        // If the implementation takes the conservative fallback, the main
        // thread is waiting in sync; release_worker breaks that test deadlock.
        probe->cv.wait(lock, [&] { return probe->forward_entered || probe->release_worker; });
        if (probe->forward_entered) {
            probe->worker_iter_count = static_cast<int>(stream->iterCount());
        }
        probe->cv.wait(lock, [&] { return probe->release_worker; });
    });
    {
        std::unique_lock<std::mutex> lock(probe->mutex);
        EXPECT_TRUE(probe->cv.wait_for(lock, std::chrono::seconds(2), [&] { return probe->worker_started; }));
    }

    absl::Status       process_status = absl::UnknownError("process did not return");
    std::exception_ptr process_exception;
    std::thread        process_thread([&] {
        try {
            process_status = executor.process(ScheduleOutput{{stream}});
        } catch (...) {
            process_exception = std::current_exception();
        }
    });
    bool               forward_before_release = false;
    bool               sampler_before_release = false;
    {
        std::unique_lock<std::mutex> lock(probe->mutex);
        forward_before_release =
            probe->cv.wait_for(lock, std::chrono::seconds(2), [&] { return probe->forward_entered; });
        // A single immediate read could race a missing pre-sampler join. Hold
        // a bounded observation window while the previous worker remains
        // blocked; sampler must not consume its host metadata in that window.
        sampler_before_release =
            forward_before_release
            && probe->cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return probe->sampler_entered; });
    }

    // Always release before joining, including when an expectation above
    // fails. This prevents a failing test from leaving the executor worker
    // blocked and contaminating a later GPU test.
    {
        std::lock_guard<std::mutex> lock(probe->mutex);
        probe->release_worker = true;
    }
    probe->cv.notify_all();
    process_thread.join();

    EXPECT_TRUE(forward_before_release);
    EXPECT_FALSE(sampler_before_release);
    // Deterministic order check: the sampler's first entry must observe the
    // release already set, independent of any wall-clock window above.
    EXPECT_TRUE(probe->sampler_entered_after_release);
    EXPECT_EQ(process_exception, nullptr);
    EXPECT_EQ(process_status.code(), absl::StatusCode::kAborted);
    EXPECT_EQ(process_status.message(), "test stops after pre-sampler ordering check");
    {
        std::lock_guard<std::mutex> lock(probe->mutex);
        // Snapshot gather must not call step() while the previous worker may
        // still inspect the old round.  The executor performs that advance
        // only after its pre-sampler join.
        EXPECT_EQ(probe->worker_iter_count, 0);
        EXPECT_EQ(probe->combo_tokens, (std::vector<int>{42}));
        EXPECT_EQ(probe->sequence_lengths, (std::vector<int>{3}));
        EXPECT_EQ(probe->combo_position_ids, (std::vector<int>{3, 3, 3}));
        EXPECT_TRUE(probe->sampler_entered);
        EXPECT_EQ(probe->sampler_iter_count, 1);
    }
    stream->decPendingAsyncBookkeepingAndMaybeRelease();
}

TEST_F(NormalBatchStreamProcessorTest, testProcessOverlapsMropeSnapshotButJoinsBeforeSampler) {
    runWithFreshExecutorFlags(checkProcessOverlapsMropeSnapshotButJoinsBeforeSampler);
}

static void checkProcessJoinsBeforeFallbackGatherWithoutMropeAnchor() {
    // The no-anchor case cannot derive a safe snapshot position. It must not
    // enter model forward while the previous worker is blocked; after release
    // it follows ordinary host gather and reaches the controlled sampler stop.
    ScopedEnvVar    device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ScopedEnvVar    stream_async_env("RTP_LLM_STREAM_ASYNC", "1");
    ScopedEnvVar    drop_broad_sync_env("RTP_LLM_DROP_BROAD_SYNC", "1");
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len                           = 128;
    model_config.vocab_size                            = 128900;
    model_config.mm_model_config.mm_position_ids_style = PositionIdsStyle::MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    RuntimeConfig runtime_config;

    auto query                             = make_shared<GenerateInput>();
    query->input_ids                       = hostIntBuffer({1, 2, 3});
    query->generate_config                 = make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens = 2;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->setIsContextStream(false);
    stream->generate_status_->status = StreamState::RUNNING;
    // This is a valid normal device state except for the MRoPE anchor.  It
    // distinguishes the anchor fallback from a generic no-state fallback.
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::full({1}, 42, cuda_i32),
        .next_seq_len_gpu      = torch::full({1}, 4, cuda_i32),
        .last_real_seq_len     = 3,
        .next_real_seq_len     = 4,
    });
    stream->incPendingAsyncBookkeeping();

    EngineInitParams params;
    params.model_config_ = model_config;
    params.py_model      = py::none();
    NormalExecutor executor(params, nullptr, false);
    auto           probe = std::make_shared<ProcessOverlapProbe>();
    executor.setModel(std::make_unique<SnapshotRecordingModel>(probe, model_config.vocab_size));
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    executor.setBatchProcessor(std::make_unique<StopAtSamplerProcessor>(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, probe));

    executor.dispatch_runner_.launch([&] {
        std::unique_lock<std::mutex> lock(probe->mutex);
        probe->worker_started = true;
        probe->cv.notify_all();
        probe->cv.wait(lock, [&] { return probe->forward_entered || probe->release_worker; });
        // This is the previous worker's commit point in the test. Once it is
        // released, ordinary host gather has a valid anchor and cannot write
        // uninitialized MRoPE positions.
        if (probe->release_worker) {
            stream->setContextPositionIds(torch::tensor({0, 0, 0, 1, 1, 1, 2, 2, 2}, torch::kInt32).reshape({3, 3}));
        }
        probe->cv.wait(lock, [&] { return probe->release_worker; });
    });
    {
        std::unique_lock<std::mutex> lock(probe->mutex);
        EXPECT_TRUE(probe->cv.wait_for(lock, std::chrono::seconds(2), [&] { return probe->worker_started; }));
    }

    absl::Status       process_status = absl::UnknownError("process did not return");
    std::exception_ptr process_exception;
    std::thread        process_thread([&] {
        try {
            process_status = executor.process(ScheduleOutput{{stream}});
        } catch (...) {
            process_exception = std::current_exception();
        }
    });
    bool               forward_before_release = false;
    {
        std::unique_lock<std::mutex> lock(probe->mutex);
        forward_before_release =
            probe->cv.wait_for(lock, std::chrono::milliseconds(100), [&] { return probe->forward_entered; });
    }

    {
        std::lock_guard<std::mutex> lock(probe->mutex);
        probe->release_worker = true;
    }
    probe->cv.notify_all();
    process_thread.join();

    EXPECT_FALSE(forward_before_release);
    // Deterministic order check: forward's first entry must observe the release
    // already set (the no-anchor path joins the previous worker first), so a
    // wrong-order regression fails even when the machine is too slow to trip
    // the bounded window above.
    EXPECT_TRUE(probe->forward_entered_after_release);
    EXPECT_EQ(process_exception, nullptr);
    EXPECT_EQ(process_status.code(), absl::StatusCode::kAborted);
    EXPECT_EQ(process_status.message(), "test stops after pre-sampler ordering check");
    {
        std::lock_guard<std::mutex> lock(probe->mutex);
        EXPECT_TRUE(probe->forward_entered);
        EXPECT_TRUE(probe->sampler_entered);
        EXPECT_EQ(probe->sampler_iter_count, 1);
    }
    stream->decPendingAsyncBookkeepingAndMaybeRelease();
}

TEST_F(NormalBatchStreamProcessorTest, testProcessJoinsBeforeFallbackGatherWithoutMropeAnchor) {
    runWithFreshExecutorFlags(checkProcessJoinsBeforeFallbackGatherWithoutMropeAnchor);
}

TEST_P(OutputDispatchTest, testSoftmaxProbs) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 2048;
    model_config.vocab_size  = 2;
    model_config.num_layers  = 2;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    RuntimeConfig                  runtime_config;
    std::shared_ptr<GenerateInput> query1         = make_shared<GenerateInput>();
    query1->input_ids                             = hostIntBuffer({1});
    query1->generate_config                       = make_shared<GenerateConfig>();
    query1->generate_config->return_logits        = true;
    query1->generate_config->return_softmax_probs = true;
    query1->generate_config->is_streaming         = true;
    GenerateStreamPtr stream1 =
        make_shared<NormalGenerateStream>(query1, model_config, runtime_config, resource_context, nullptr);
    BatchKVCacheResource addr1;
    addr1.resetBatchSize(1);
    addr1.initGroups(cache_config);
    addr1.setBatchBlocks(0, "default", {1});
    stream1->setKVCache(addr1);

    std::list<GenerateStreamPtr> streams;
    streams.emplace_back(stream1);

    for (const auto& stream : streams) {
        stream->generate_status_->status = StreamState::RUNNING;
    }
    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false,
                                         GetParam());

    StreamGroups stream_groups(streams);
    TensorHolder holder;
    auto         merge_input_status = processor.gatherModelInput(stream_groups, holder);
    EXPECT_TRUE(merge_input_status.ok());

    SamplerInputs sampler_inputs;
    MergedOutput  merge_outputs;
    auto          hidden_tensor                = torch::tensor({1.0f, 2.0f}).reshape({1, 2}).to(torch::kCUDA);
    auto          logits_tensor                = torch::tensor({1.0f, 2.0f}).reshape({1, 2}).to(torch::kCUDA);
    merge_outputs.model_output.hidden_states   = hidden_tensor;
    merge_outputs.model_output.logits          = logits_tensor;
    merge_outputs.sampler_output.token_ids     = torch::tensor({0, 1}, torch::kInt32).reshape({1, 2});
    merge_outputs.sampler_output.cum_log_probs = torch::tensor({1.0f}).to(torch::kCUDA);
    auto status                                = processor.dispatch(stream_groups, merge_outputs);
    EXPECT_TRUE(status.ok());
    auto output_status = stream1->nextOutput(1000);
    ASSERT_TRUE(output_status.ok());
    const auto& outputs = output_status.value().generate_outputs;
    ASSERT_EQ(outputs.size(), 1u);
    ASSERT_TRUE(outputs[0].logits.has_value());
    EXPECT_EQ(toVec<float>(*outputs[0].logits), (std::vector<float>{1.0f, 2.0f}));

    auto softmax_probs = stream1->getSoftmaxProbs();
    EXPECT_TRUE(softmax_probs.defined());
    EXPECT_EQ(2048, softmax_probs.numel());
    EXPECT_NEAR(0.731058, softmax_probs.data_ptr<float>()[1], 0.0001);
}

TEST_P(OutputDispatchTest, testParallelDispatchMultipleStreams) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 2;
    model_config.num_layers  = 1;
    RuntimeConfig runtime_config;

    auto make_stream = [&](int input_token) {
        auto query                                   = make_shared<GenerateInput>();
        query->input_ids                             = hostIntBuffer({input_token});
        query->generate_config                       = make_shared<GenerateConfig>();
        query->generate_config->return_softmax_probs = true;
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };
    auto stream1 = make_stream(0);
    auto stream2 = make_stream(1);

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false,
                                         GetParam());
    EXPECT_EQ(processor.output_dispatcher_->thread_pool_ != nullptr, GetParam() > 0);

    StreamGroups stream_groups({stream1, stream2});
    MergedOutput merge_outputs;
    merge_outputs.model_output.logits =
        torch::tensor({1.0f, 2.0f, 3.0f, 1.0f}, torch::kFloat32).reshape({2, 2}).to(torch::kCUDA);
    merge_outputs.sampler_output.token_ids     = torch::tensor({0, 1, 1, 0}, torch::kInt32).reshape({2, 2});
    merge_outputs.sampler_output.success       = torch::tensor({true, true}, torch::kBool);
    merge_outputs.sampler_output.cum_log_probs = torch::tensor({1.0f, 2.0f}, torch::kFloat32).to(torch::kCUDA);

    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    ASSERT_FALSE(stream1->hasError());
    ASSERT_FALSE(stream2->hasError());
    EXPECT_EQ(stream1->completeTokenIdsVec(0), (std::vector<int>{0, 1}));
    EXPECT_EQ(stream2->completeTokenIdsVec(0), (std::vector<int>{1, 0}));

    auto stream1_probs = stream1->getSoftmaxProbs();
    auto stream2_probs = stream2->getSoftmaxProbs();
    ASSERT_TRUE(stream1_probs.defined());
    ASSERT_TRUE(stream2_probs.defined());
    EXPECT_NEAR(stream1_probs.data_ptr<float>()[1], 0.731058f, 0.0001f);
    EXPECT_NEAR(stream2_probs.data_ptr<float>()[1], 0.880797f, 0.0001f);
}

TEST_P(OutputDispatchTest, testMixedPromptLengthsAndBeamExpansion) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 10;
    model_config.num_layers  = 1;
    RuntimeConfig runtime_config;

    auto make_stream = [&](std::vector<int32_t> prompt, bool beam) {
        auto query                                   = make_shared<GenerateInput>();
        query->input_ids                             = hostIntBuffer(std::move(prompt));
        query->generate_config                       = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens       = 1;
        query->generate_config->return_hidden_states = true;
        query->generate_config->return_logits        = true;
        query->generate_config->return_softmax_probs = true;
        query->generate_config->calculate_loss       = 2;
        if (beam) {
            query->generate_config->variable_num_beams = {2};
        }
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };
    // Input row offsets are 0/1/2, output row offsets are 0/1/3, and
    // all-logits token offsets are 0/1/3. The last stream catches offset drift.
    auto         first = make_stream({0}, false);
    auto         beam  = make_stream({1, 0}, true);
    auto         last  = make_stream({2, 2, 1}, false);
    StreamGroups groups({first, beam, last});
    ASSERT_EQ(groups.totalSamplerBatchSizeIn(), 3u);
    ASSERT_EQ(groups.totalSamplerBatchSizeOut(), 4u);
    ASSERT_EQ(groups.modelExecuteTokenSize(), 6u);
    ASSERT_EQ(beam->currentBatchSize(), 1);
    ASSERT_EQ(beam->nextBatchSize(), 2);

    const auto logits = torch::tensor({0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 9.f, 7.f, 5.f, 3.f, 1.f,
                                       0.f, 2.f, 4.f, 6.f, 8.f, 2.f, 0.f, 4.f, 1.f, 6.f, 3.f, 8.f, 5.f, 9.f, 7.f})
                            .reshape({3, 10});
    const auto hidden = torch::tensor({11.f, 12.f, 21.f, 22.f, 31.f, 32.f}).reshape({3, 2});
    // Distinct distributions per token; adding a row-wise constant would hide
    // incorrect slicing because cross entropy is invariant to that constant.
    const auto all_logits =
        torch::tensor({0.f, 1.f, 2.f, 3.f, 1.f, 0.f, 1.f, 4.f, 2.f, 2.f, 0.f, 5.f, 6.f, 3.f, 1.f, 1.f, 2.f, 7.f})
            .reshape({6, 3});
    MergedOutput merged;
    merged.model_output.logits        = logits.to(torch::kCUDA);
    merged.model_output.hidden_states = hidden.to(torch::kCUDA);
    merged.model_output.all_logits    = all_logits.to(torch::kCUDA);
    merged.sampler_output.token_ids =
        torch::tensor({0, 9, 9, 4, 1, 0, 2, 9, 1, 0, 3, 9, 2, 2, 1, 5}, torch::kInt32).reshape({4, 4});
    merged.sampler_output.beam_index    = torch::tensor({0, 0, 0, 0}, torch::kInt32);
    merged.sampler_output.success       = torch::tensor({true, true, true}, torch::kBool);
    merged.sampler_output.cum_log_probs = torch::tensor({-1.f, -2.f, -3.f, -4.f}).to(torch::kCUDA);
    NormalOutputDispatcher dispatcher({}, GetParam());
    ASSERT_TRUE(dispatcher.dispatch(groups, merged).ok());

    // Computing probabilities must preserve the model logits, including beam rows.
    EXPECT_TRUE(torch::equal(merged.model_output.logits.cpu(), logits));

    EXPECT_EQ(first->completeTokenIdsVec(0), (std::vector<int>{0, 4}));
    EXPECT_EQ(beam->completeTokenIdsVec(0), (std::vector<int>{1, 0, 2}));
    EXPECT_EQ(beam->completeTokenIdsVec(1), (std::vector<int>{1, 0, 3}));
    EXPECT_EQ(last->completeTokenIdsVec(0), (std::vector<int>{2, 2, 1, 5}));
    const std::vector<std::shared_ptr<NormalGenerateStream>> streams{first, beam, last};
    const std::vector<std::vector<int>>                      tokens{{4}, {2, 3}, {5}};
    for (size_t i = 0; i < streams.size(); ++i) {
        SCOPED_TRACE(i);
        ASSERT_FALSE(streams[i]->hasError());
        auto output = streams[i]->nextOutput();
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs.size(), tokens[i].size());
        auto expected_probs = torch::softmax(logits[i], -1);
        auto probs          = streams[i]->getSoftmaxProbs();
        for (size_t row = 0; row < tokens[i].size(); ++row) {
            const auto& result = output.value().generate_outputs[row];
            ASSERT_TRUE(result.logits.has_value());
            ASSERT_TRUE(result.hidden_states.has_value());
            EXPECT_EQ(toVec<float>(*result.logits), toVec<float>(logits[i]));
            EXPECT_EQ(toVec<float>(*result.hidden_states), toVec<float>(hidden[i]));
            EXPECT_NEAR(probs[row][streams[i]->inputLength()].item<float>(),
                        expected_probs[tokens[i][row]].item<float>(),
                        1e-5);
        }
    }
    EXPECT_FALSE(first->getLoss().defined());
    ASSERT_TRUE(beam->getLoss().defined());
    ASSERT_TRUE(last->getLoss().defined());
    EXPECT_TRUE(torch::allclose(beam->getLoss(), -torch::log_softmax(all_logits[1], -1)[0].reshape({1})));
    EXPECT_TRUE(torch::allclose(
        last->getLoss(),
        torch::stack({-torch::log_softmax(all_logits[3], -1)[2], -torch::log_softmax(all_logits[4], -1)[1]})));
}

TEST_F(NormalBatchStreamProcessorTest, testParallelDispatchWaitsForAllWorkersBeforePropagatingException) {
    class ControlledStream: public NormalGenerateStream {
    public:
        using NormalGenerateStream::NormalGenerateStream;

        void updateOutput(const StreamUpdateInfo& update_info) override {
            before_update();
            NormalGenerateStream::updateOutput(update_info);
            update_completed = true;
        }

        std::function<void()> before_update;
        std::atomic<bool>     update_completed{false};
    };

    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 2;
    model_config.num_layers  = 1;
    RuntimeConfig runtime_config;
    auto          make_stream = [&]() {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = hostIntBuffer({0});
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        auto stream = make_shared<ControlledStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };
    auto failing_stream = make_stream();
    auto delayed_stream = make_stream();

    std::promise<void> release_delayed;
    auto               gate = release_delayed.get_future().share();
    std::promise<void> delayed_started;
    auto               started = delayed_started.get_future().share();
    std::promise<void> worker_throwing;
    auto               throwing   = worker_throwing.get_future();
    delayed_stream->before_update = [&]() {
        delayed_started.set_value();
        gate.wait();
    };
    failing_stream->before_update = [&]() {
        started.wait();
        worker_throwing.set_value();
        throw std::runtime_error("output dispatch worker failed");
    };

    NormalOutputDispatcher dispatcher({}, 2);
    ASSERT_NE(dispatcher.thread_pool_, nullptr);
    StreamGroups stream_groups({failing_stream, delayed_stream});
    MergedOutput merge_outputs;
    merge_outputs.sampler_output.token_ids = torch::tensor({0, 1, 0, 1}, torch::kInt32).reshape({2, 2});
    const auto dispatch_stream             = cuda_graph::graphGetCurrentStream();
    auto       result                      = std::async(std::launch::async, [&]() {
        cuda_graph::GraphStreamGuard stream_guard(dispatch_stream);
        return dispatcher.dispatch(stream_groups, merge_outputs);
    });

    // Always release the gate before any fatal assertion or future destruction.
    EXPECT_EQ(throwing.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_EQ(result.wait_for(std::chrono::milliseconds(100)), std::future_status::timeout);
    EXPECT_FALSE(delayed_stream->update_completed.load());
    release_delayed.set_value();

    try {
        const auto status = result.get();
        FAIL() << "dispatch silently ignored the worker exception: " << status.ToString();
    } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "output dispatch worker failed");
        EXPECT_TRUE(delayed_stream->update_completed.load());
    }
    EXPECT_EQ(delayed_stream->completeTokenIdsVec(0), (std::vector<int>{0, 1}));
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabMapsGreedyTokenBeforeStreamUpdate) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig();
    RuntimeConfig   runtime_config;

    auto query             = make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({2});
    query->generate_config = make_shared<GenerateConfig>();
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    StreamGroups                stream_groups({stream});
    MergedOutput                merge_outputs;
    merge_outputs.sampler_output.token_ids = torch::tensor({2, 2}, torch::kInt32).reshape({1, 2});

    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{2, 7}));
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabSamplerFailureDoesNotBlockPeerStream) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig();
    RuntimeConfig   runtime_config;

    auto make_stream = [&]() {
        auto query             = make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({2});
        query->generate_config = make_shared<GenerateConfig>();
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };
    auto failed_stream  = make_stream();
    auto healthy_stream = make_stream();

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    StreamGroups                stream_groups({failed_stream, healthy_stream});
    MergedOutput                merge_outputs;
    merge_outputs.sampler_output.token_ids = torch::tensor({2, 99, 2, 2}, torch::kInt32).reshape({2, 2});
    merge_outputs.sampler_output.success   = torch::tensor({false, true}, torch::kBool);

    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    EXPECT_TRUE(failed_stream->hasError());
    EXPECT_EQ(failed_stream->completeTokenIdsVec(0), (std::vector<int>{2}));
    EXPECT_FALSE(healthy_stream->hasError());
    EXPECT_EQ(healthy_stream->completeTokenIdsVec(0), (std::vector<int>{2, 7}));
}

TEST_F(NormalBatchStreamProcessorTest, testInvalidCompactTokenDoesNotIndexProbabilitiesOrBlockPeer) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig();
    RuntimeConfig   runtime_config;

    auto make_stream = [&]() {
        auto query                                   = make_shared<GenerateInput>();
        query->input_ids                             = hostIntBuffer({2});
        query->generate_config                       = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens       = 1;
        query->generate_config->return_softmax_probs = true;
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };
    auto failed_stream  = make_stream();
    auto healthy_stream = make_stream();

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    StreamGroups                stream_groups({failed_stream, healthy_stream});
    MergedOutput                merge_outputs;
    merge_outputs.model_output.logits =
        torch::tensor({0.0f, 1.0f, 9.0f, 0.0f, 1.0f, 9.0f}, torch::kFloat32).reshape({2, 3}).to(torch::kCUDA);
    merge_outputs.sampler_output.token_ids = torch::tensor({2, 99, 2, 2}, torch::kInt32).reshape({2, 2});
    merge_outputs.sampler_output.success   = torch::tensor({true, true}, torch::kBool);

    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    EXPECT_TRUE(failed_stream->hasError());
    EXPECT_EQ(failed_stream->completeTokenIdsVec(0), (std::vector<int>{2}));
    EXPECT_FALSE(healthy_stream->hasError());
    EXPECT_EQ(healthy_stream->completeTokenIdsVec(0), (std::vector<int>{2, 7}));
}

TEST_P(OutputDispatchTest, testDynamicBeamRejectsParentOutsidePreviousBatch) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig({0, 1, 2, 4, 7, 9});
    RuntimeConfig   runtime_config;

    auto query                                 = make_shared<GenerateInput>();
    query->input_ids                           = hostIntBuffer({2});
    query->generate_config                     = make_shared<GenerateConfig>();
    query->generate_config->variable_num_beams = {2};
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    ASSERT_FALSE(stream->hasError());
    stream->generate_status_->status = StreamState::RUNNING;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false,
                                         GetParam());
    StreamGroups                stream_groups({stream});
    MergedOutput                merge_outputs;
    merge_outputs.sampler_output.token_ids  = torch::tensor({2, 1, 2, 1}, torch::kInt32).reshape({2, 2});
    merge_outputs.sampler_output.beam_index = torch::tensor({0, 1}, torch::kInt32);
    merge_outputs.sampler_output.success    = torch::tensor({true}, torch::kBool);

    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{2}));
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabRestoresOnlyCurrentBeamToken) {
    NormalOutputDispatcher dispatcher({0, 2, 4, 7, 9});
    auto batch_token_ids   = torch::tensor({100, 3, 101, 200, 4, 201}, torch::kInt32).reshape({2, 3}).contiguous();
    auto current_token_ids = torch::tensor({3, 4}, torch::kInt32).reshape({2, 1}).contiguous();
    GenerateStreamPtr unused_stream;

    ASSERT_TRUE(dispatcher.restoreCurrentTokenIds(unused_stream, batch_token_ids, current_token_ids, 1));
    EXPECT_EQ(toVec<int32_t>(batch_token_ids), (std::vector<int32_t>{100, 7, 101, 200, 9, 201}));
    EXPECT_EQ(toVec<int32_t>(current_token_ids), (std::vector<int32_t>{7, 9}));
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabSelectedProbabilityUsesCompactToken) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig();
    RuntimeConfig   runtime_config;

    auto query                                   = make_shared<GenerateInput>();
    query->input_ids                             = hostIntBuffer({2});
    query->generate_config                       = make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens       = 1;
    query->generate_config->return_softmax_probs = true;
    query->generate_config->return_logprobs      = true;
    query->generate_config->top_logprobs         = 5;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    StreamGroups                stream_groups({stream});
    MergedOutput                merge_outputs;
    merge_outputs.model_output.logits =
        torch::tensor({0.0f, 1.0f, 9.0f}, torch::kFloat32).reshape({1, 3}).to(torch::kCUDA);
    merge_outputs.sampler_output.token_ids = torch::tensor({2, 2}, torch::kInt32).reshape({1, 2});

    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{2, 7}));
    const auto expected_probability = torch::softmax(torch::tensor({0.0f, 1.0f, 9.0f}), -1)[2].item<float>();
    EXPECT_NEAR(stream->getSoftmaxProbs()[0][1].item<float>(), expected_probability, 1e-6);
    auto result = stream->nextOutput(100);
    ASSERT_TRUE(result.ok());
    const auto& output            = result.value().generate_outputs.at(0);
    auto        expected_logprobs = torch::log_softmax(torch::tensor({0.0f, 1.0f, 9.0f}), -1);
    ASSERT_EQ(output.logprobs_count, 1);
    ASSERT_TRUE(output.token_logprobs.has_value());
    ASSERT_TRUE(output.top_logprob_token_ids.has_value());
    ASSERT_TRUE(output.top_logprobs.has_value());
    EXPECT_NEAR(output.token_logprobs.value()[0].item<float>(), expected_logprobs[2].item<float>(), 1e-6);
    EXPECT_EQ(toVec<int32_t>(output.top_logprob_token_ids.value()), (std::vector<int32_t>{7, 2, 0}));
    EXPECT_TRUE(torch::allclose(output.top_logprobs.value(), expected_logprobs.flip({0}).reshape({1, 3})));
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabClampsPositiveTopKToLogitsWidth) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig({0, 7});
    RuntimeConfig   runtime_config;

    auto query                    = make_shared<GenerateInput>();
    query->input_ids              = hostIntBuffer({2});
    query->generate_config        = make_shared<GenerateConfig>();
    query->generate_config->top_k = 8;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    StreamGroups                stream_groups({stream});
    GptModelOutputs             model_output;
    model_output.logits = torch::zeros({1, 2}, torch::kFloat32).to(torch::kCUDA);

    auto sampler_inputs = processor.gatherSamplerInput(stream_groups, GptModelInputs(), model_output);
    ASSERT_TRUE(sampler_inputs.ok());
    EXPECT_EQ(sampler_inputs->top_k.data_ptr<int32_t>()[0], 2);
}

TEST_F(NormalBatchStreamProcessorTest, testDisabledOutputVocabMasksPaddedLogits) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 10;
    model_config.num_layers  = 1;
    RuntimeConfig runtime_config;

    auto query                               = make_shared<GenerateInput>();
    query->input_ids                         = hostIntBuffer({2});
    query->generate_config                   = make_shared<GenerateConfig>();
    query->generate_config->top_k            = 8;
    query->generate_config->return_all_probs = ReturnAllProbsMode::DEFAULT;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    StreamGroups                stream_groups({stream});
    GptModelOutputs             model_output;
    model_output.logits = torch::zeros({1, 16}, torch::kFloat32).to(torch::kCUDA);
    model_output.logits.narrow(1, 10, 6).fill_(100.0f);

    auto sampler_inputs = processor.gatherSamplerInput(stream_groups, GptModelInputs(), model_output);
    ASSERT_TRUE(sampler_inputs.ok());
    EXPECT_EQ(sampler_inputs->top_k.data_ptr<int32_t>()[0], 8);
    EXPECT_EQ(sampler_inputs->probability_output, SamplerProbabilityOutput::DENSE);
    EXPECT_TRUE(torch::isneginf(sampler_inputs->logits.narrow(1, 10, 6)).all().item<bool>());
    Sampler sampler({});
    EXPECT_EQ(sampler.forward(*sampler_inputs).all_probs.size(1), 16);
}

TEST_F(NormalBatchStreamProcessorTest, testPaddedSizeLargerThanKKeepsDispatchAndSamplingOnK) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig({0, 2, 7}, /*padded_size=*/8);
    RuntimeConfig   runtime_config;

    auto query                              = make_shared<GenerateInput>();
    query->input_ids                        = hostIntBuffer({2});
    query->generate_config                  = make_shared<GenerateConfig>();
    query->generate_config->top_k           = 8;
    query->generate_config->max_new_tokens  = 1;
    query->generate_config->return_logprobs = true;
    query->generate_config->top_logprobs    = 5;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;
    EXPECT_EQ(stream->outputVocabSize(), 3u);

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);
    StreamGroups                stream_groups({stream});

    // top_k is clamped to the K-wide logits, not to the padded width P
    GptModelOutputs model_output;
    model_output.logits = torch::tensor({0.0f, 1.0f, 2.0f}, torch::kFloat32).reshape({1, 3}).to(torch::kCUDA);
    auto sampler_inputs = processor.gatherSamplerInput(stream_groups, GptModelInputs(), model_output);
    ASSERT_TRUE(sampler_inputs.ok());
    EXPECT_EQ(sampler_inputs->vocab_size, 3u);
    EXPECT_EQ(sampler_inputs->top_k.data_ptr<int32_t>()[0], 3);

    // dispatch consumes K-wide results; compact-id restoration is insensitive to P
    ASSERT_EQ(sampler_inputs->raw_logprobs_logits.size(1), 3);
    auto expected_logprobs = torch::log_softmax(sampler_inputs->raw_logprobs_logits.cpu(), -1);
    sampler_inputs->logits.fill_(100.0f);
    MergedOutput merge_outputs;
    merge_outputs.sampler_output.raw_logprobs_logits      = sampler_inputs->raw_logprobs_logits;
    merge_outputs.sampler_output.raw_logprobs_row_indices = sampler_inputs->raw_logprobs_row_indices;
    merge_outputs.sampler_output.token_ids                = torch::tensor({2, 2}, torch::kInt32).reshape({1, 2});
    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{2, 7}));
    auto result = stream->nextOutput(100);
    ASSERT_TRUE(result.ok());
    const auto& output = result.value().generate_outputs.at(0);
    ASSERT_EQ(output.logprobs_count, 1);
    ASSERT_TRUE(output.token_logprobs.has_value());
    ASSERT_TRUE(output.top_logprob_token_ids.has_value());
    ASSERT_TRUE(output.top_logprobs.has_value());
    EXPECT_NEAR(output.token_logprobs.value()[0].item<float>(), expected_logprobs[0][2].item<float>(), 1e-6);
    EXPECT_EQ(toVec<int32_t>(output.top_logprob_token_ids.value()), (std::vector<int32_t>{7, 2, 0}));
    EXPECT_TRUE(torch::allclose(output.top_logprobs.value(), expected_logprobs.flip({1})));
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabPassesCompactEosOnlyToMultiSeqProcessor) {
    ResourceContext resource_context;
    auto            model_config             = makeOutputVocabModelConfig({0, 2, 4, 7, 9});
    model_config.special_tokens.eos_token_id = 7;
    RuntimeConfig runtime_config;

    auto query                                   = make_shared<GenerateInput>();
    query->input_ids                             = hostIntBuffer({2});
    query->generate_config                       = make_shared<GenerateConfig>();
    query->generate_config->num_return_sequences = 2;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);

    ASSERT_FALSE(stream->hasError());
    auto& logits_processor_list_ = stream->sampling_state_.logits_processors;
    ASSERT_EQ(logits_processor_list_.size(), 1);
    ASSERT_NE(std::dynamic_pointer_cast<MultiSeqLogitsProcessor>(logits_processor_list_[0]), nullptr);

    SamplerInputs inputs;
    inputs.logits        = torch::zeros({2, 5}, torch::kFloat32).to(torch::kCUDA);
    inputs.finished_mask = torch::tensor({false, true}, torch::kBool);
    logits_processor_list_[0]->process(inputs, 0, 2);

    auto processed_logits = inputs.logits.cpu();
    // CUDA masks with -inf and ROCm with the lowest finite float. Verify the
    // sampling contract instead: a finished row can select only compact EOS.
    auto probabilities = processed_logits.softmax(-1);
    for (int token_id = 0; token_id < 5; ++token_id) {
        EXPECT_FLOAT_EQ(processed_logits[0][token_id].item<float>(), 0.0f);
        if (token_id == 3) {
            EXPECT_FLOAT_EQ(processed_logits[1][token_id].item<float>(), 0.0f);
            EXPECT_FLOAT_EQ(probabilities[1][token_id].item<float>(), 1.0f);
        } else {
            EXPECT_FLOAT_EQ(probabilities[1][token_id].item<float>(), 0.0f);
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabRejectsUnsupportedRequestOnCurrentStream) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig();
    RuntimeConfig   runtime_config;

    auto penalty_query                                 = make_shared<GenerateInput>();
    penalty_query->input_ids                           = hostIntBuffer({2});
    penalty_query->generate_config                     = make_shared<GenerateConfig>();
    penalty_query->generate_config->repetition_penalty = 1.1f;
    auto penalty_stream =
        make_shared<NormalGenerateStream>(penalty_query, model_config, runtime_config, resource_context, nullptr);
    EXPECT_TRUE(penalty_stream->hasError());
    EXPECT_EQ(penalty_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);

    auto beam_query                        = make_shared<GenerateInput>();
    beam_query->input_ids                  = hostIntBuffer({2});
    beam_query->generate_config            = make_shared<GenerateConfig>();
    beam_query->generate_config->num_beams = 2;
    auto beam_stream =
        make_shared<NormalGenerateStream>(beam_query, model_config, runtime_config, resource_context, nullptr);
    EXPECT_TRUE(beam_stream->hasError());
    EXPECT_EQ(beam_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);

    auto think_query                                  = make_shared<GenerateInput>();
    think_query->input_ids                            = hostIntBuffer({2});
    think_query->generate_config                      = make_shared<GenerateConfig>();
    think_query->generate_config->in_think_mode       = true;
    think_query->generate_config->max_thinking_tokens = 1;
    think_query->generate_config->end_think_token_ids = {7};
    auto think_stream =
        make_shared<NormalGenerateStream>(think_query, model_config, runtime_config, resource_context, nullptr);
    EXPECT_TRUE(think_stream->hasError());
    EXPECT_EQ(think_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabRejectsEachUnsupportedConfigItem) {
    ResourceContext resource_context;
    auto            model_config = makeOutputVocabModelConfig();
    RuntimeConfig   runtime_config;

    struct RejectCase {
        std::string                          message_keyword;
        std::function<void(GenerateConfig&)> mutate;
    };
    std::vector<RejectCase> cases = {
        {"repetition", [](GenerateConfig& c) { c.repetition_penalty = 1.1f; }},
        {"presence", [](GenerateConfig& c) { c.presence_penalty = 0.1f; }},
        {"frequency", [](GenerateConfig& c) { c.frequency_penalty = 0.1f; }},
        {"no_repeat_ngram_size", [](GenerateConfig& c) { c.no_repeat_ngram_size = 2; }},
        {"full-vocabulary logits", [](GenerateConfig& c) { c.return_logits = true; }},
        {"full-vocabulary logits", [](GenerateConfig& c) { c.return_prompt_logits = true; }},
        {"full-vocabulary logits", [](GenerateConfig& c) { c.return_all_probs = ReturnAllProbsMode::DEFAULT; }},
        {"full-vocabulary logits", [](GenerateConfig& c) { c.calculate_loss = 1; }},
        {"full-vocabulary logits", [](GenerateConfig& c) { c.select_tokens_id = {2}; }},
        {"full-vocabulary logits", [](GenerateConfig& c) { c.select_tokens_str = {"a"}; }},
        {"think mode", [](GenerateConfig& c) { c.in_think_mode = true; }},
    };
    for (const auto& reject_case : cases) {
        auto query             = make_shared<GenerateInput>();
        query->input_ids       = hostIntBuffer({2});
        query->generate_config = make_shared<GenerateConfig>();
        reject_case.mutate(*query->generate_config);
        auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        EXPECT_TRUE(stream->hasError()) << "keyword=" << reject_case.message_keyword;
        EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS) << "keyword=" << reject_case.message_keyword;
        EXPECT_NE(stream->statusInfo().ToString().find(reject_case.message_keyword), std::string::npos)
            << "keyword=" << reject_case.message_keyword;
    }
}

TEST_F(NormalBatchStreamProcessorTest, testOutputVocabRejectsMissingPrimaryEos) {
    ResourceContext resource_context;
    // Default special_tokens.eos_token_id is 0; this vocabulary does not contain it.
    auto          model_config = makeOutputVocabModelConfig({2, 4, 7});
    RuntimeConfig runtime_config;

    auto query             = make_shared<GenerateInput>();
    query->input_ids       = hostIntBuffer({2});
    query->generate_config = make_shared<GenerateConfig>();
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_NE(stream->statusInfo().ToString().find("EOS"), std::string::npos);
}

TEST_P(OutputDispatchTest, testDynamicBeamDispatchReordersAndPlacesTokenAtSeqLength) {
    ResourceContext resource_context;
    ModelConfig     model_config;  // no output vocab: beam layout is orthogonal to pruning
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 10;
    model_config.num_layers  = 1;
    RuntimeConfig runtime_config;

    auto query                                   = make_shared<GenerateInput>();
    query->input_ids                             = hostIntBuffer({5});
    query->generate_config                       = make_shared<GenerateConfig>();
    query->generate_config->variable_num_beams   = {2, 2};
    query->generate_config->max_new_tokens       = 2;
    query->generate_config->return_hidden_states = true;
    query->generate_config->return_logits        = true;
    query->generate_config->return_softmax_probs = true;
    auto stream = make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    ASSERT_FALSE(stream->hasError());

    // Advance one beam step so currentBatchSize == nextBatchSize == 2 and the
    // stream uses the beam token layout (seqLength 1 -> 2).
    int  error_token_id = -1;
    auto first_tokens   = torch::tensor({5, 1, 5, 2}, torch::kInt32).reshape({2, 2});
    ASSERT_TRUE(
        stream->complete_token_ids_->update(first_tokens, 0, 1, 1, 8, 10, true, stream->streamId(), error_token_id));
    stream->generate_status_->status = StreamState::RUNNING;
    ASSERT_EQ(stream->currentBatchSize(), 2);
    ASSERT_EQ(stream->nextBatchSize(), 2);

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    NormalBatchStreamProcessor  processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false,
                                         GetParam());
    StreamGroups                stream_groups({stream});
    MergedOutput                merge_outputs;
    // Per-output-beam rows; the new token sits at column seqLength()==2 while the
    // trailing column holds a different token, so a wrong token_position (last column)
    // would be observable instead of silently passing.
    merge_outputs.sampler_output.token_ids  = torch::tensor({5, 1, 2, 1, 5, 2, 3, 1}, torch::kInt32).reshape({2, 4});
    merge_outputs.sampler_output.beam_index = torch::tensor({1, 0}, torch::kInt32);
    merge_outputs.sampler_output.success    = torch::tensor({true, true}, torch::kBool);
    // Distinct per-row values so parent reordering is observable.
    merge_outputs.model_output.hidden_states =
        torch::tensor({10.0f, 10.0f, 20.0f, 20.0f}).reshape({2, 2}).to(torch::kCUDA);
    merge_outputs.model_output.logits =
        torch::tensor({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}).reshape({2, 4}).to(torch::kCUDA);

    ASSERT_TRUE(processor.dispatch(stream_groups, merge_outputs).ok());
    ASSERT_FALSE(stream->hasError()) << "code=" << static_cast<int>(stream->statusInfo().code())
                                     << " msg=" << stream->statusInfo().ToString();

    // (1) New tokens land in the seqLength column (index 2), not the last column,
    // and each beam keeps its own parent history.
    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{5, 1, 2}));
    EXPECT_EQ(stream->completeTokenIdsVec(1), (std::vector<int>{5, 2, 3}));

    // (2) Hidden states and logits follow beam_index: output row 0 <- parent row 1,
    // output row 1 <- parent row 0.
    auto outputs_status = stream->nextOutput();
    ASSERT_TRUE(outputs_status.ok());
    auto outputs = std::move(outputs_status.value());
    ASSERT_EQ(outputs.generate_outputs.size(), 2u);
    ASSERT_TRUE(outputs.generate_outputs[0].hidden_states.has_value());
    ASSERT_TRUE(outputs.generate_outputs[1].hidden_states.has_value());
    ASSERT_TRUE(outputs.generate_outputs[0].logits.has_value());
    ASSERT_TRUE(outputs.generate_outputs[1].logits.has_value());
    EXPECT_EQ(toVec<float>(*outputs.generate_outputs[0].hidden_states), (std::vector<float>{20.0f, 20.0f}));
    EXPECT_EQ(toVec<float>(*outputs.generate_outputs[1].hidden_states), (std::vector<float>{10.0f, 10.0f}));
    EXPECT_EQ(toVec<float>(*outputs.generate_outputs[0].logits), (std::vector<float>{4.0f, 5.0f, 6.0f, 7.0f}));
    EXPECT_EQ(toVec<float>(*outputs.generate_outputs[1].logits), (std::vector<float>{0.0f, 1.0f, 2.0f, 3.0f}));

    // (3) Softmax probabilities are gathered from the parent's raw logits row:
    // beam 0 <- raw row 1 at token 2, beam 1 <- raw row 0 at token 3.
    auto probs = stream->getSoftmaxProbs();
    ASSERT_TRUE(probs.defined());
    const auto row1_softmax  = torch::softmax(torch::tensor({4.0f, 5.0f, 6.0f, 7.0f}), -1);
    const auto row0_softmax  = torch::softmax(torch::tensor({0.0f, 1.0f, 2.0f, 3.0f}), -1);
    bool       beam0_matched = false, beam1_matched = false;
    for (int pos = 0; pos < probs.size(1); ++pos) {
        if (std::abs(probs[0][pos].item<float>() - row1_softmax[2].item<float>()) < 1e-5) {
            beam0_matched = true;
        }
        if (std::abs(probs[1][pos].item<float>() - row0_softmax[3].item<float>()) < 1e-5) {
            beam1_matched = true;
        }
    }
    EXPECT_TRUE(beam0_matched);
    EXPECT_TRUE(beam1_matched);
}

TEST_P(OutputDispatchTest, testLoss) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len = 2048;
    model_config.vocab_size  = 2048;
    model_config.num_layers  = 2;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    RuntimeConfig                  runtime_config;
    std::shared_ptr<GenerateInput> query1   = make_shared<GenerateInput>();
    query1->input_ids                       = hostIntBuffer({1});
    query1->generate_config                 = make_shared<GenerateConfig>();
    query1->generate_config->calculate_loss = 1;
    GenerateStreamPtr stream1 =
        make_shared<NormalGenerateStream>(query1, model_config, runtime_config, resource_context, nullptr);
    BatchKVCacheResource addr1;
    addr1.resetBatchSize(1);
    addr1.initGroups(cache_config);
    addr1.setBatchBlocks(0, "default", {1});
    stream1->setKVCache(addr1);

    std::shared_ptr<GenerateInput> query3         = make_shared<GenerateInput>();
    query3->input_ids                             = hostIntBuffer({0, 1});
    query3->generate_config                       = make_shared<GenerateConfig>();
    query3->generate_config->calculate_loss       = 2;
    query3->generate_config->max_new_tokens       = 1;
    query3->generate_config->return_hidden_states = true;
    GenerateStreamPtr stream3 =
        make_shared<NormalGenerateStream>(query3, model_config, runtime_config, resource_context, nullptr);
    BatchKVCacheResource addr3;
    addr3.resetBatchSize(1);
    addr3.initGroups(cache_config);
    addr3.setBatchBlocks(0, "default", {9});
    stream3->setKVCache(addr3);

    std::shared_ptr<GenerateInput> query4   = make_shared<GenerateInput>();
    query4->input_ids                       = hostIntBuffer({0, 1, 0});
    query4->generate_config                 = make_shared<GenerateConfig>();
    query4->generate_config->calculate_loss = 1;
    GenerateStreamPtr stream4 =
        make_shared<NormalGenerateStream>(query4, model_config, runtime_config, resource_context, nullptr);
    BatchKVCacheResource addr4;
    addr4.resetBatchSize(1);
    addr4.initGroups(cache_config);
    addr4.setBatchBlocks(0, "default", {11, 12});
    stream4->setKVCache(addr4);

    std::list<GenerateStreamPtr> streams;
    streams.emplace_back(stream1);
    streams.emplace_back(stream3);
    streams.emplace_back(stream4);

    for (const auto& stream : streams) {
        stream->generate_status_->status = StreamState::RUNNING;
    }
    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false,
                                         GetParam());

    StreamGroups stream_groups(streams);
    TensorHolder holder;
    auto         merge_input_status = processor.gatherModelInput(stream_groups, holder);
    EXPECT_TRUE(merge_input_status.ok());
    EXPECT_TRUE(merge_input_status.value().need_all_logits);

    SamplerInputs sampler_inputs;
    MergedOutput  merge_outputs;
    auto loss_hidden_tensor = torch::tensor({1.0f, 2.0f, 5.0f, 6.0f, 11.0f, 12.0f}).reshape({3, 2}).to(torch::kCUDA);
    auto loss_logits_tensor = torch::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}).reshape({3, 2}).to(torch::kCUDA);
    auto loss_all_logits_tensor =
        torch::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f})
            .reshape({6, 2})
            .to(torch::kCUDA);
    merge_outputs.model_output.hidden_states = loss_hidden_tensor;
    merge_outputs.model_output.logits        = loss_logits_tensor;
    merge_outputs.model_output.all_logits    = loss_all_logits_tensor;
    merge_outputs.sampler_output.token_ids =
        torch::tensor({0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1}, torch::kInt32).reshape({3, 4});
    merge_outputs.sampler_output.cum_log_probs = torch::tensor({1.0f, 2.0f, 3.0f}).to(torch::kCUDA);
    auto status                                = processor.dispatch(stream_groups, merge_outputs);
    EXPECT_TRUE(status.ok());
    EXPECT_FALSE(stream1->getLoss().defined());
    EXPECT_TRUE(stream3->getLoss().defined());
    auto loss3 = stream3->getLoss();
    EXPECT_EQ(1, loss3.numel());
    EXPECT_NEAR(0.31326, loss3.data_ptr<float>()[0], 0.0001);
    auto output3 = stream3->nextOutput(1000);
    ASSERT_TRUE(output3.ok());
    ASSERT_EQ(output3.value().generate_outputs.size(), 1);
    ASSERT_TRUE(output3.value().generate_outputs[0].hidden_states.has_value());
    EXPECT_EQ(toVec<float>(*output3.value().generate_outputs[0].hidden_states), (std::vector<float>{5.0f, 6.0f}));
    EXPECT_TRUE(stream4->getLoss().defined());
    auto loss4 = stream4->getLoss();
    EXPECT_EQ(2, loss4.numel());
    EXPECT_NEAR(2.25525, *(torch::mean(loss4).exp().data_ptr<float>()), 0.0001);
}

TEST_P(OutputDispatchTest, testCustomOutputDispatch) {
    ModelConfig model_config;
    model_config.max_seq_len = 2048;
    model_config.vocab_size  = 2048;
    model_config.num_layers  = 2;
    CacheConfig cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    NormalBatchStreamProcessor processor(model_config,
                                         {},
                                         {},
                                         cache_config,
                                         /*module_id=*/0,
                                         false,
                                         GetParam());
    auto make_stream = [&](bool decode) {
        auto query                                   = make_shared<GenerateInput>();
        query->input_ids                             = hostIntBuffer({0, 1});
        query->generate_config                       = make_shared<GenerateConfig>();
        query->custom_output_token_position          = decode ? -1 : 0;
        query->generate_config->is_streaming         = true;
        query->generate_config->num_return_sequences = decode ? 1 : 2;
        query->generate_config->max_new_tokens       = 2;
        auto stream =
            make_shared<NormalGenerateStream>(query, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
        if (decode) {
            query->input_ids = hostIntBuffer({0});
            stream->setIsContextStream(false);
        }
        BatchKVCacheResource addr;
        addr.resetBatchSize(stream->currentBatchSize());
        addr.initGroups(cache_config);
        for (int i = 0; i < stream->currentBatchSize(); ++i) {
            addr.setBatchBlocks(i, "default", {1, 2});
        }
        stream->setKVCache(addr);
        stream->generate_status_->status = StreamState::RUNNING;
        return stream;
    };
    // Mixed decode, cached and selected requests must keep their row correspondence.
    for (const auto& [score_rows, cached_first] : {std::pair{2, false},
                                                   std::pair{2, true},
                                                   std::pair{0, false},
                                                   std::pair{0, true},
                                                   std::pair{1, false},
                                                   std::pair{1, true}}) {
        auto decode  = make_stream(true);
        auto context = make_stream(false);
        auto cached  = make_stream(false);
        cached->setReuseLength(1);  // The scoring token at position 0 is already cached.
        StreamGroups groups(cached_first ? std::list<GenerateStreamPtr>{decode, cached, context} :
                                           std::list<GenerateStreamPtr>{decode, context, cached});
        TensorHolder holder;
        auto         input = processor.gatherModelInput(groups, holder);
        ASSERT_TRUE(input.ok());
        EXPECT_EQ(toVec<int64_t>(input->custom_output_indexes),
                  cached_first ? (std::vector<int64_t>{3, 5}) : (std::vector<int64_t>{1, 3}));
        EXPECT_EQ(cached->reuseLength(), 1);
        MergedOutput outputs;
        outputs.sampler_output.token_ids = torch::tensor({{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}}, torch::kInt32);
        if (score_rows == 0) {
            outputs.model_output.custom_output_error = "handler failure";
        } else {
            outputs.model_output.custom_output =
                torch::tensor({{5.f, 6.f}, {7.f, 8.f}}, torch::kCUDA).narrow(0, 0, score_rows);
        }
        ASSERT_TRUE(processor.dispatch(groups, outputs).ok());
        auto decode_result = decode->nextOutput(100);
        ASSERT_TRUE(decode_result.ok());
        EXPECT_FALSE(decode_result.value().generate_outputs[0].custom_output.has_value());
        auto cached_result = cached->nextOutput(100);
        ASSERT_TRUE(cached_result.ok());  // Another request's head failure must not affect this request.
        for (const auto& output : cached_result.value().generate_outputs) {
            EXPECT_FALSE(output.custom_output.has_value());
            EXPECT_FALSE(output.finished);
        }
        auto result = context->nextOutput(100);
        if (score_rows < 2) {
            EXPECT_FALSE(result.ok());
            EXPECT_FALSE(context->isActive());
            EXPECT_EQ(context->statusInfo().ToString(),
                      score_rows == 0 ? "custom output processor failed: handler failure" :
                                        "custom output row count mismatch");
        } else {
            for (int step = 0; step < 2; ++step) {
                ASSERT_TRUE(result.ok());
                ASSERT_EQ(result.value().generate_outputs.size(), 2u);
                for (int i = 0; i < 2; ++i) {
                    const auto& output = result.value().generate_outputs[i];
                    ASSERT_TRUE(output.custom_output.has_value());
                    EXPECT_FALSE(output.custom_output->is_cuda());
                    EXPECT_EQ(toVec<float>(*output.custom_output), (std::vector<float>{5.f + 2 * i, 6.f + 2 * i}));
                    EXPECT_EQ(output.finished, step == 1);
                }
                if (step == 0) {
                    context->setIsContextStream(false);
                    outputs.model_output             = {};
                    outputs.sampler_output.token_ids = torch::tensor({{2}, {2}}, torch::kInt32);
                    ASSERT_TRUE(processor.dispatch(StreamGroups({context}), outputs).ok());
                    result = context->nextOutput(100);
                }
            }
        }
    }
}

TEST_F(NormalBatchStreamProcessorTest, testMultimodalGatherBatch) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len                   = 2048;
    model_config.vocab_size                    = 2048;
    model_config.num_layers                    = 2;
    model_config.attn_config.kv_cache_dtype    = KvCacheDataType::FP8;
    model_config.mm_model_config.is_multimodal = true;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    profiling_debug_logging_config.enable_model_inputs_log = true;
    CacheConfig cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    RuntimeConfig              runtime_config;
    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);

    std::shared_ptr<GenerateInput> query1 = make_shared<GenerateInput>();
    query1->input_ids                     = hostIntBuffer({1, -1, -1, -1, 2});
    query1->generate_config               = make_shared<GenerateConfig>();
    query1->mm_locs                       = torch::tensor({1}, torch::kInt32);
    query1->text_tokens_mask              = torch::tensor({1, 0, 0, 0, 1}, torch::kInt32);
    query1->multimodal_features           = {torch::rand({3, 10}, torch::kFloat16)};
    GenerateStreamPtr stream1 =
        make_shared<NormalGenerateStream>(query1, model_config, runtime_config, resource_context, nullptr);
    stream1->setIsContextStream(true);

    std::shared_ptr<GenerateInput> query2 = make_shared<GenerateInput>();
    query2->input_ids                     = hostIntBuffer({3, 4, 5});
    query2->generate_config               = make_shared<GenerateConfig>();
    GenerateStreamPtr stream2 =
        make_shared<NormalGenerateStream>(query2, model_config, runtime_config, resource_context, nullptr);
    stream2->setIsContextStream(true);

    std::shared_ptr<GenerateInput> query3 = make_shared<GenerateInput>();
    query3->input_ids                     = hostIntBuffer({6, 7, -1, -1, 8});
    query3->generate_config               = make_shared<GenerateConfig>();
    query3->mm_locs                       = torch::tensor({2}, torch::kInt32);
    query3->text_tokens_mask              = torch::tensor({1, 1, 0, 0, 1}, torch::kInt32);
    query3->multimodal_features           = {torch::rand({2, 10}, torch::kFloat16)};
    GenerateStreamPtr stream3 =
        make_shared<NormalGenerateStream>(query3, model_config, runtime_config, resource_context, nullptr);
    stream3->setIsContextStream(true);

    std::list<GenerateStreamPtr> streams;
    streams.emplace_back(stream1);
    streams.emplace_back(stream2);
    streams.emplace_back(stream3);

    for (const auto& stream : streams) {
        stream->generate_status_->status = StreamState::RUNNING;
    }

    {
        StreamGroups stream_groups(streams);
        TensorHolder holder;

        auto merge_input_status = processor.gatherModelInput(stream_groups, holder);
        EXPECT_TRUE(merge_input_status.ok());

        auto&       model_input      = merge_input_status.value();
        vector<int> combo_tokens     = {1, -1, -1, -1, 2, 3, 4, 5, 6, 7, -1, -1, 8};
        vector<int> input_lengths    = {5, 3, 5};
        vector<int> text_tokens_mask = {1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1};
        vector<int> mm_features_locs = {1, 10};

        EXPECT_EQ(combo_tokens, toVec<int>(model_input.combo_tokens));
        EXPECT_EQ(input_lengths, toVec<int>(model_input.input_lengths));
        EXPECT_EQ(text_tokens_mask, toVec<int>(model_input.text_tokens_mask));
        EXPECT_EQ(mm_features_locs, toVec<int>(model_input.mm_features_locs));

        EXPECT_EQ(model_input.multimodal_features.value().size(), 2);
        EXPECT_EQ(model_input.multimodal_features.value()[0].numel(), 3 * 10);
        EXPECT_EQ(model_input.multimodal_features.value()[1].numel(), 2 * 10);
        ASSERT_TRUE(model_input.request_is_multimodal.has_value());
        EXPECT_EQ(*model_input.request_is_multimodal, (std::vector<bool>{true, false, true}));
    }
    {
        stream1->setReuseLength(4);
        stream3->setReuseLength(4);
        StreamGroups stream_groups(streams);
        TensorHolder holder;
        auto         result = processor.gatherModelInput(stream_groups, holder);
        ASSERT_TRUE(result.ok());
        const auto& model_input = result.value();
        EXPECT_FALSE(model_input.multimodal_features.has_value());
        EXPECT_EQ(toVec<int>(model_input.combo_tokens), (vector<int>{2, 3, 4, 5, 8}));
        ASSERT_TRUE(model_input.all_input_token_ids.has_value());
        EXPECT_EQ(toVec<int>(model_input.all_input_token_ids->at(0)), (vector<int>{1, -1, -1, -1, 2}));
        EXPECT_EQ(toVec<int>(model_input.all_input_token_ids->at(2)), (vector<int>{6, 7, -1, -1, 8}));
        ASSERT_TRUE(model_input.request_is_multimodal.has_value());
        EXPECT_EQ(*model_input.request_is_multimodal, (std::vector<bool>{true, false, true}));
    }
}

TEST_F(NormalBatchStreamProcessorTest, testPartiallyReusedMultimodalFeatureIsNormalizedWithinItsStream) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len                   = 2048;
    model_config.vocab_size                    = 2048;
    model_config.num_layers                    = 2;
    model_config.attn_config.kv_cache_dtype    = KvCacheDataType::FP8;
    model_config.mm_model_config.is_multimodal = true;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    RuntimeConfig              runtime_config;
    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);

    auto query1             = make_shared<GenerateInput>();
    query1->input_ids       = hostIntBuffer({11, 12, 13, 14});
    query1->generate_config = make_shared<GenerateConfig>();
    GenerateStreamPtr stream1 =
        make_shared<NormalGenerateStream>(query1, model_config, runtime_config, resource_context, nullptr);
    stream1->setIsContextStream(true);

    auto fully_reused_feature   = torch::arange(2, torch::kFloat32).reshape({1, 2});
    auto fully_reused_deepstack = torch::arange(4, torch::kFloat32).reshape({2, 1, 2});
    auto feature                = torch::arange(12, torch::kFloat32).reshape({6, 2});
    auto deepstack              = torch::arange(24, torch::kFloat32).reshape({2, 6, 2});
    auto query2                 = make_shared<GenerateInput>();
    query2->input_ids           = hostIntBuffer({-1, -1, -1, -1, -1, -1, -1, 21});
    query2->generate_config     = make_shared<GenerateConfig>();
    query2->mm_locs             = torch::tensor({0, 1}, torch::kInt32);
    query2->text_tokens_mask    = torch::tensor({0, 0, 0, 0, 0, 0, 0, 1}, torch::kInt32);
    query2->multimodal_features = {fully_reused_feature, feature};
    query2->mm_extra_input      = std::vector<torch::Tensor>{fully_reused_deepstack.flatten(), deepstack.flatten()};
    GenerateStreamPtr stream2 =
        make_shared<NormalGenerateStream>(query2, model_config, runtime_config, resource_context, nullptr);
    stream2->setIsContextStream(true);
    stream2->setReuseLength(3);

    std::list<GenerateStreamPtr> streams{stream1, stream2};
    for (const auto& stream : streams) {
        stream->generate_status_->status = StreamState::RUNNING;
    }

    StreamGroups stream_groups(streams);
    TensorHolder holder;
    auto         merge_input_status = processor.gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(merge_input_status.ok());

    auto& model_input = merge_input_status.value();
    EXPECT_EQ(toVec<int>(model_input.combo_tokens), (vector<int>{11, 12, 13, 14, -1, -1, -1, -1, 21}));
    EXPECT_EQ(toVec<int>(model_input.input_lengths), (vector<int>{4, 5}));
    EXPECT_EQ(toVec<int>(model_input.mm_features_locs), (vector<int>{4}));
    EXPECT_EQ(toVec<int>(model_input.text_tokens_mask), (vector<int>{1, 1, 1, 1, 0, 0, 0, 0, 1}));

    ASSERT_TRUE(model_input.multimodal_features.has_value());
    ASSERT_EQ(model_input.multimodal_features.value().size(), 1);
    EXPECT_TRUE(torch::equal(model_input.multimodal_features.value()[0].cpu(), feature.slice(0, 2, 6)));

    ASSERT_TRUE(model_input.mm_extra_input.has_value());
    ASSERT_EQ(model_input.mm_extra_input.value().size(), 1);
    EXPECT_TRUE(torch::equal(model_input.mm_extra_input.value()[0].cpu().reshape({2, 4, 2}), deepstack.slice(1, 2, 6)));

    // The stream retains the complete ViT output for later reuse decisions.
    ASSERT_EQ(stream2->multimodalFeatures().size(), 2);
    EXPECT_TRUE(torch::equal(stream2->multimodalFeatures()[0], fully_reused_feature));
    EXPECT_TRUE(torch::equal(stream2->multimodalFeatures()[1], feature));
}

TEST_F(NormalBatchStreamProcessorTest, testMisalignedMultimodalExtraInputIsRejected) {
    ResourceContext resource_context;
    ModelConfig     model_config;
    model_config.max_seq_len                   = 2048;
    model_config.vocab_size                    = 2048;
    model_config.num_layers                    = 2;
    model_config.attn_config.kv_cache_dtype    = KvCacheDataType::FP8;
    model_config.mm_model_config.is_multimodal = true;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config;
    initFullCacheConfig(cache_config, model_config.num_layers);
    RuntimeConfig              runtime_config;
    NormalBatchStreamProcessor processor(model_config,
                                         pd_sep_config,
                                         profiling_debug_logging_config,
                                         cache_config,
                                         /*module_id=*/0,
                                         false);

    auto feature               = torch::arange(12, torch::kFloat32).reshape({6, 2});
    auto query                 = make_shared<GenerateInput>();
    query->input_ids           = hostIntBuffer({-1, -1, -1, -1, -1, -1, 21});
    query->generate_config     = make_shared<GenerateConfig>();
    query->mm_locs             = torch::tensor({0}, torch::kInt32);
    query->text_tokens_mask    = torch::tensor({0, 0, 0, 0, 0, 0, 1}, torch::kInt32);
    query->multimodal_features = {feature};
    query->mm_extra_input      = std::vector<torch::Tensor>{torch::arange(3, torch::kFloat32)};
    GenerateStreamPtr stream =
        make_shared<NormalGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
    stream->setIsContextStream(true);
    stream->generate_status_->status = StreamState::RUNNING;

    std::list<GenerateStreamPtr> streams{stream};
    StreamGroups                 stream_groups(streams);
    TensorHolder                 holder;
    bool                         threw = false;
    try {
        (void)processor.gatherModelInput(stream_groups, holder);
    } catch (const std::runtime_error& e) {
        threw = true;
        EXPECT_NE(std::string(e.what()).find("not divisible"), std::string::npos);
    }
    EXPECT_TRUE(threw);
}

TEST_F(ChunkedPrefillBatchStreamProcessorTest, testChunkedPrefillPositionIdsCopyCurrentChunkOnly) {
    auto chunk_stream = makeMiddleChunkStream({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
    chunk_stream->setReuseLength(8);

    StreamGroups stream_groups({chunk_stream});
    TensorHolder holder;
    auto         merge_input_status = processor_->gatherModelInput(stream_groups, holder);
    ASSERT_TRUE(merge_input_status.ok()) << merge_input_status.status().ToString();

    auto&       model_input        = merge_input_status.value();
    vector<int> combo_tokens       = {9, 10, 11, 12, 13, 14, 15, 16};
    vector<int> combo_position_ids = {8, 9, 10, 11, 12, 13, 14, 15};

    EXPECT_EQ(combo_tokens, toVec<int>(model_input.combo_tokens));
    EXPECT_EQ(combo_position_ids, toVec<int>(model_input.combo_position_ids));
}

TEST_F(ChunkedPrefillBatchStreamProcessorTest, testAllAttentionChunkInputsPreservePrefixesAndCacheRows) {
    struct AttentionCase {
        const char*    tag;
        KVCacheSpecPtr spec;
        CacheGroupType type;
        bool           shared = false;
    };
    const AttentionCase cases[] = {
        {"mha", std::make_shared<MHAKVCacheSpec>("mha", 128, 128, 1), CacheGroupType::FULL},
        {"mla", std::make_shared<MLAKVCacheSpec>("mla", 128, 128, 1), CacheGroupType::FULL},
        {"linear", std::make_shared<LinearKVCacheSpec>("linear", 128, 128, 1), CacheGroupType::LINEAR},
        {"swa_kv", std::make_shared<MHAKVCacheSpec>("swa_kv", 128, 128, 1), CacheGroupType::SWA},
        {"csa_kv", std::make_shared<CompressedKVCacheSpec>("csa_kv", 128, 128, 1), CacheGroupType::FULL},
        {"csa_state", std::make_shared<FixedStateCacheSpec>("csa_state", 128, 128, 1), CacheGroupType::SWA},
        {"indexer_kv", std::make_shared<CompressedKVCacheSpec>("indexer_kv", 128, 128, 1), CacheGroupType::FULL},
        {"indexer_state", std::make_shared<FixedStateCacheSpec>("indexer_state", 128, 128, 1), CacheGroupType::SWA},
        {"hca_kv", std::make_shared<CompressedKVCacheSpec>("hca_kv", 128, 128, 1), CacheGroupType::FULL},
        {"hca_state", std::make_shared<FixedStateCacheSpec>("hca_state", 128, 128, 1), CacheGroupType::SWA, true},
    };
    for (const auto& attention : cases) {
        for (const bool reuse : {false, true}) {
            SCOPED_TRACE(std::string(attention.tag) + " reuse=" + std::to_string(reuse));
            CacheConfig cache_config;
            cache_config.seq_size_per_block    = 128;
            test::setGroupedSpecs(cache_config,
                                  {attention.spec},
                                  /*layer_num=*/1,
                                  {{0}},
                                  {attention.type},
                                  {attention.tag});
            auto group                       = cache_config.mainTopology().groups().front();
            group.block_num                  = 256;
            group.policy.shared_chunk_state  = attention.shared;
            group.policy.enable_prefix_reuse = !attention.shared;
            group.policy.active_tail_blocks  = 1;
            group.policy.sliding_window_size = attention.type == CacheGroupType::SWA ? 128 : 0;
            cache_config.setTopology(0, {group}, {{0, {attention.tag}}});
            ResourceContext context;
            context.cache_manager = std::make_shared<KVCacheManager>(cache_config);
            context.reuse_cache   = reuse;
            RuntimeConfig runtime;
            runtime.fifo_scheduler_config.prefill_chunk_size = 256;
            NormalBatchStreamProcessor   processor(model_config_,
                                                 PDSepConfig{},
                                                 ProfilingDebugLoggingConfig{},
                                                 cache_config,
                                                 /*module_id=*/0,
                                                 false);
            const bool                   cyclic = !reuse && attention.type != CacheGroupType::FULL && !attention.shared;
            const BlockIndicesType       owning = attention.shared ? BlockIndicesType{-1, -1, -1, 41} :
                                                  cyclic           ? BlockIndicesType{-1, 11, 23, 37} :
                                                                     BlockIndicesType{11, 23, 37, 41};
            std::list<GenerateStreamPtr> streams;
            for (int row = 0; row < 2; ++row) {
                std::vector<int32_t> tokens(401);
                std::iota(tokens.begin(), tokens.end(), 1 + row * 1000);
                auto input                   = std::make_shared<GenerateInput>();
                input->request_id            = row + 1;
                input->input_ids             = hostIntBuffer(tokens);
                input->generate_config       = std::make_shared<GenerateConfig>();
                input->need_release_resource = false;  // This test owns IDs, not pool allocations.
                auto stream = std::make_shared<NormalGenerateStream>(input, model_config_, runtime, context, nullptr);
                stream->generate_status_->status = StreamState::RUNNING;
                auto row_owning                  = owning;
                for (auto& block : row_owning) {
                    if (block > 0) {
                        block += row * 100;
                    }
                }
                stream->kvCachePtr()->mutableBlockIds(0, attention.tag).assign(row_owning);
                streams.push_back(stream);
            }
            for (int round = 0; round < 3; ++round) {
                const std::vector<int32_t> prefixes =
                    round == 0 ? std::vector<int32_t>{0, 128} : std::vector<int32_t>(2, round == 1 ? 256 : 384);
                const std::vector<int32_t> lengths =
                    round == 0 ? std::vector<int32_t>{256, 128} : std::vector<int32_t>(2, round == 1 ? 128 : 17);
                std::vector<int32_t> tokens, positions;
                int                  row = 0;
                for (const auto& stream : streams) {
                    if (round == 0) {
                        stream->setReuseLength(prefixes[row]);
                        stream->setInitialReuseLength(prefixes[row]);
                    }
                    EXPECT_EQ(stream->prefixLength(), prefixes[row]);
                    stream->setChunkSize(lengths[row]);
                    for (int pos = prefixes[row]; pos < prefixes[row] + lengths[row]; ++pos) {
                        tokens.push_back(pos + 1 + row * 1000);
                        positions.push_back(pos);
                    }
                    ++row;
                }
                StreamGroups groups(streams);
                TensorHolder holder;
                auto         result = processor.gatherModelInput(groups, holder);
                ASSERT_TRUE(result.ok()) << result.status().ToString();
                const auto& inputs = result.value();
                EXPECT_EQ(toVec<int32_t>(inputs.combo_tokens), tokens);
                EXPECT_EQ(toVec<int32_t>(inputs.combo_position_ids), positions);
                EXPECT_EQ(toVec<int32_t>(inputs.input_lengths), lengths);
                EXPECT_EQ(toVec<int32_t>(inputs.prefix_lengths), prefixes);
                EXPECT_EQ(toVec<int64_t>(inputs.request_id), (std::vector<int64_t>{1, 2}));
                EXPECT_EQ(toVec<int32_t>(inputs.cache_store_publish_start_tokens),
                          round == 0 ? std::vector<int32_t>({0, 0}) : prefixes);
                EXPECT_EQ(inputs.sequence_lengths.numel(), 0);
                auto standalone = processor.gatherKvCacheKernelBlockId(groups, {attention.tag}, holder);
                ASSERT_TRUE(standalone.ok()) << standalone.status().ToString();
                row = 0;
                for (const auto& stream : streams) {
                    auto expected   = cyclic ? BlockIndicesType{37, 11, 23, 37} : owning;
                    auto row_owning = owning;
                    for (auto* ids : {&expected, &row_owning}) {
                        for (auto& block : *ids) {
                            if (block > 0) {
                                block += row * 100;
                            }
                        }
                    }
                    if (attention.shared) {
                        expected.assign(4, NULL_BLOCK_IDX);
                        expected[(prefixes[row] + lengths[row] - 1) / 128] = 41 + row * 100;
                    }
                    EXPECT_EQ(toVec<int32_t>(inputs.kv_cache_kernel_block_id[0][row]), expected);
                    EXPECT_EQ(toVec<int32_t>(standalone.value()[0][row]), expected);
                    EXPECT_EQ(toVec<int32_t>(inputs.kv_cache_block_id[0][row]),
                              (attention.shared || cyclic) && round < 2 ? BlockIndicesType(4, NULL_BLOCK_IDX) :
                                                                          row_owning);
                    EXPECT_EQ(stream->kvCachePtr()->blocks(0, attention.tag), row_owning);
                    EXPECT_EQ(stream->initialReuseLength(), row * 128);
                    if (stream->isMiddleChunk()) {
                        stream->advanceChunk();
                    }
                    ++row;
                }
            }
        }
    }
}

TEST_F(ChunkedPrefillBatchStreamProcessorTest, testChunkedPrefillSamplerInputSkipsSamplingAndGenerator) {
    auto chunk_config         = make_shared<GenerateConfig>();
    chunk_config->do_sample   = true;
    chunk_config->random_seed = 123;
    auto chunk_stream =
        makeMiddleChunkStream({10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27}, chunk_config);

    auto plain_config         = make_shared<GenerateConfig>();
    plain_config->do_sample   = true;
    plain_config->random_seed = 456;
    auto plain_stream         = makeRunningStream({1, 2, 3}, plain_config);

    StreamGroups    stream_groups({chunk_stream, plain_stream});
    GptModelOutputs model_output;
    model_output.logits = torch::zeros({2, model_config_.vocab_size}, torch::kFloat32);

    auto sampler_input_status = processor_->gatherSamplerInput(stream_groups, GptModelInputs{}, model_output);
    ASSERT_TRUE(sampler_input_status.ok()) << sampler_input_status.status().ToString();
    auto& sampler_inputs = sampler_input_status.value();

    auto* do_sample = reinterpret_cast<bool*>(sampler_inputs.do_sample.data_ptr());
    EXPECT_FALSE(do_sample[0]);
    EXPECT_FALSE(sampler_inputs.generator[0].defined());
    EXPECT_TRUE(do_sample[1]);
    EXPECT_TRUE(sampler_inputs.generator[1].defined());
}

TEST_F(ChunkedPrefillBatchStreamProcessorTest, testMiddleChunkDoesNotAdvanceNormalDeviceState) {
    autil::EnvGuard device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    auto            stream = makeRunningStream({1, 2, 3, 4, 5, 6, 7, 8});
    stream->setChunkSize(4);
    setKvCacheBlocks(stream, {1});

    EngineInitParams params;
    params.model_config_                         = model_config_;
    params.model_config_.has_positional_encoding = false;
    params.py_model                              = py::none();
    NormalExecutor             executor(params, nullptr, true);
    NormalBatchStreamProcessor processor(params.model_config_,
                                         PDSepConfig{},
                                         ProfilingDebugLoggingConfig{},
                                         cache_config_,
                                         /*module_id=*/0,
                                         false);
    MergedOutput               outputs;
    outputs.sampler_output.token_ids = torch::tensor({42}, torch::kInt32).reshape({1, 1}).cuda();
    outputs.sampler_output.success   = torch::tensor({true}, torch::kBool);

    StreamGroups middle_groups({stream});
    ASSERT_TRUE(stream->isMiddleChunk());
    executor.publishNormalDeviceState(middle_groups, outputs.sampler_output);
    EXPECT_FALSE(stream->getNormalAsyncDeviceState().next_seq_len_gpu.defined());
    ASSERT_TRUE(processor.dispatch(middle_groups, outputs).ok());
    EXPECT_EQ(stream->seqLength(), 8);
    EXPECT_EQ(stream->reuseLength(), 4);

    StreamGroups final_groups({stream});
    ASSERT_FALSE(stream->isMiddleChunk());
    executor.publishNormalDeviceState(final_groups, outputs.sampler_output);
    ASSERT_TRUE(processor.dispatch(final_groups, outputs).ok());
    EXPECT_EQ(stream->seqLength(), 9);
    EXPECT_EQ(stream->getNormalAsyncDeviceState().next_real_seq_len, 9);
    EXPECT_EQ(toVec<int32_t>(stream->getNormalAsyncDeviceState().next_seq_len_gpu), (vector<int32_t>{9}));

    StreamGroups decode_groups({stream});
    TensorHolder holder;
    auto         inputs = processor.gatherModelInput(decode_groups, holder);
    ASSERT_TRUE(inputs.ok()) << inputs.status().ToString();
    ASSERT_TRUE(inputs->sequence_lengths.is_cuda());
    EXPECT_EQ(toVec<int32_t>(inputs->sequence_lengths), (vector<int32_t>{8}));
    EXPECT_EQ(toVec<int32_t>(inputs->combo_tokens), (vector<int32_t>{42}));
}

TEST_F(ChunkedPrefillBatchStreamProcessorTest, testMiddleChunkPreservesNormalDeviceStateAndSamplerRowOrder) {
    auto       middle_stream = makeMiddleChunkStream({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18});
    auto       plain_stream  = makeRunningStream({1, 2, 3});
    const auto cuda_i32      = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    middle_stream->setNormalAsyncDeviceState(GenerateStream::NormalAsyncDeviceState{
        .last_sample_token_gpu = torch::full({1}, 41, cuda_i32),
        .next_seq_len_gpu      = torch::full({1}, 10, cuda_i32),
        .last_real_seq_len     = 9,
        .next_real_seq_len     = 10,
    });

    EngineInitParams params;
    params.model_config_ = model_config_;
    params.py_model      = py::none();
    NormalExecutor executor(params, nullptr, true);
    SamplerOutput  outputs;
    outputs.token_ids = torch::tensor({42, 43}, torch::kInt32).reshape({2, 1}).cuda();
    executor.publishNormalDeviceState(StreamGroups({middle_stream, plain_stream}), outputs);

    const auto& middle_state = middle_stream->getNormalAsyncDeviceState();
    EXPECT_EQ(middle_state.next_real_seq_len, 10);
    EXPECT_EQ(toVec<int32_t>(middle_state.next_seq_len_gpu), (vector<int32_t>{10}));
    EXPECT_EQ(toVec<int32_t>(middle_state.last_sample_token_gpu), (vector<int32_t>{41}));
    const auto& plain_state = plain_stream->getNormalAsyncDeviceState();
    EXPECT_EQ(plain_state.next_real_seq_len, 4);
    EXPECT_EQ(toVec<int32_t>(plain_state.last_sample_token_gpu), (vector<int32_t>{43}));
}

TEST_F(NormalBatchStreamProcessorTest, WritebackReadinessExcludesSampledToken) {
    ModelConfig model;
    model.max_seq_len = 64;
    model.vocab_size  = 4;
    model.num_layers  = 2;
    CacheConfig cache;
    initFullCacheConfig(cache, model.num_layers);
    auto input             = std::make_shared<GenerateInput>();
    input->input_ids       = hostIntBuffer({1, 2});
    input->generate_config = std::make_shared<GenerateConfig>();
    auto stream = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, ResourceContext{}, nullptr);
    stream->generate_status_->status = StreamState::RUNNING;
    NormalBatchStreamProcessor processor(
        model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, cache, kMainCacheModuleId, false);
    StreamGroups               streams({stream});
    MergedOutput               output;
    output.sampler_output.token_ids = torch::tensor({1, 2, 3}, torch::kInt32).reshape({1, 3});
    ASSERT_TRUE(processor.dispatch(streams, output).ok());
    EXPECT_EQ(stream->seqLength(), 3);
    EXPECT_EQ(stream->writebackKVReadyTokenCount(), 2);
}

}  // namespace rtp_llm
