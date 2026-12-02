#include "c10/util/intrusive_ptr.h"
#include "autil/TimeUtility.h"
#include "torch/all.h"
#include <algorithm>
#include <cstdlib>
#include <future>
#include <limits>

#define private public
#include "rtp_llm/cpp/normal_engine/NormalEngine.h"
#undef private

#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/models/models_weight/W.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/pipeline/PPExecutor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/engine_base/schedulers/FIFOScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/PPScheduler.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/normal_engine/test/MockEngine.h"
#include "rtp_llm/cpp/telemetry/PhaseSpanSynthesizer.h"
#include "rtp_llm/cpp/telemetry/TelemetryRuntime.h"
#include "opentelemetry/exporters/memory/in_memory_span_exporter_factory.h"
#include "gmock/gmock-actions.h"
#include "gmock/gmock-function-mocker.h"
#include "gtest/gtest.h"
#include <limits>
#include <memory>
#include <pybind11/embed.h>

namespace py = pybind11;

using namespace std;
namespace W = rtp_llm::W;

namespace rtp_llm {

class NormalEngineTest: public DeviceTestBase {
public:
};

TEST_F(NormalEngineTest, StopRetainsScheduledResourcesUntilForwardFinishes) {
    autil::EnvGuard async("RTP_LLM_STREAM_ASYNC", "0");
    ModelConfig     model_config;
    RuntimeConfig   runtime_config;
    KVCacheConfig   kv_cache_config;
    auto            params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.runtime_config.warm_up = false;
    std::promise<void> entered, resume;
    auto               entered_future  = entered.get_future();
    auto               resume_future   = resume.get_future();
    NormalExecutor::test_model_factory = [&](const GptModelInitParams&) {
        return std::make_unique<MockModel>(model_config.vocab_size, [&](const GptModelInputs&) {
            entered.set_value();
            EXPECT_EQ(resume_future.wait_for(std::chrono::seconds(10)), std::future_status::ready);
        });
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset;
    auto engine                            = std::make_shared<NormalEngine>(params, nullptr);
    auto input                             = std::make_shared<GenerateInput>();
    input->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
    input->generate_config                 = std::make_shared<GenerateConfig>();
    input->generate_config->max_new_tokens = 4;
    auto stream                            = engine->enqueue(input);
    ASSERT_EQ(entered_future.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    auto  stopped             = std::async(std::launch::async, [&] { return engine->stop(); });
    auto* scheduler           = static_cast<FIFOScheduler*>(engine->scheduler_.get());
    bool  released_in_forward = false;
    {
        std::unique_lock<std::mutex> lock(scheduler->lock_);
        EXPECT_TRUE(scheduler->cond_.wait_for(lock, std::chrono::seconds(5), [&] { return scheduler->stop_.load(); }));
        released_in_forward = stream->streamCacheResource().isResourceReleased();
    }
    resume.set_value();
    ASSERT_EQ(stopped.wait_for(std::chrono::seconds(10)), std::future_status::ready);
    EXPECT_TRUE(stopped.get().ok());
    EXPECT_FALSE(released_in_forward);
    EXPECT_TRUE(stream->streamCacheResource().isResourceReleased());
}

namespace {

/** Exercise real speculative initialization without loading a checkpoint or submitting model work. */
std::unique_ptr<ProposeModelEngineInitParams> makeLocalProposalParams(const EngineInitParams& params) {
    auto modules    = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
    auto draft      = std::make_unique<EngineInitParams>(params);
    draft->model_id = params.model_id + 1;
    if (params.sp_config.type == SP_TYPE_DSPARK) {
        const auto options                  = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
        draft->gpt_weights.dspark_markov_w1 = torch::zeros({params.model_config_.vocab_size, 1}, options);
        draft->gpt_weights.dspark_markov_w2 = torch::zeros({params.model_config_.vocab_size, 1}, options);
    }
    modules->push_back(std::move(draft));
    return std::make_unique<ProposeModelEngineInitParams>(
        params.sp_config.type, params.sp_config.gen_num_per_cycle, std::move(modules));
}

}  // namespace

#if USING_CUDA
namespace {

struct PPWarmupObserved {};
struct UnexpectedWarmupExecutor {};

/** Stop inside the real constructor's warmup before cache negotiation or the engine loop starts. */
class PPWarmupProbeModel: public ModelBase {
public:
    using Observer = std::function<void(const GptModelInputs&)>;

    PPWarmupProbeModel(int stage, Observer observer, size_t forward_count = 1):
        stage_(stage), observer_(std::move(observer)), remaining_forwards_(forward_count) {}

    GptModelOutputs forward(const GptModelInputs& input) override {
        EXPECT_EQ(input.pp_intermediates.empty(), stage_ == 0);
        if (stage_ != 0) {
            EXPECT_TRUE(torch::equal(input.pp_intermediates.at("hidden_states"),
                                     torch::zeros({input.combo_tokens.numel(), 4})));
        }
        observer_(input);
        if (--remaining_forwards_ == 0) {
            throw PPWarmupObserved{};
        }
        return {};
    }

    PPIntermediateTensors makePPWarmUpInputTensors(const GptModelInputs& input, bool) override {
        return {{{"hidden_states", torch::zeros({input.combo_tokens.numel(), 4})}}};
    }

private:
    int      stage_;
    Observer observer_;
    size_t   remaining_forwards_;
};

struct PPWarmupFactoryGuard {
    NormalExecutor::ModelFactory normal_factory = std::move(NormalExecutor::test_model_factory);
    PPExecutor::ModelFactory     pp_factory     = std::move(PPExecutor::test_model_factory);

    PPWarmupFactoryGuard() {
        NormalExecutor::test_model_factory = [](const GptModelInitParams&) -> std::unique_ptr<ModelBase> {
            ADD_FAILURE() << "NormalEngine selected NormalExecutor for PP warmup";
            throw UnexpectedWarmupExecutor{};
        };
    }

    ~PPWarmupFactoryGuard() {
        NormalExecutor::test_model_factory = std::move(normal_factory);
        PPExecutor::test_model_factory     = std::move(pp_factory);
    }
};

}  // namespace
#endif

TEST_F(NormalEngineTest, testExecutorDecodesCopyRowsUsingPayloadTags) {
    class CopyPayloadProcessor: public NormalBatchStreamProcessor {
    public:
        CopyPayloadProcessor(const ModelConfig& model, const CacheConfig& config, torch::Tensor mapping):
            NormalBatchStreamProcessor(model, PDSepConfig{}, ProfilingDebugLoggingConfig{}, config, false),
            mapping_(std::move(mapping)) {}

        absl::StatusOr<GptModelInputs>
        gatherModelInput(const StreamGroups& groups, TensorHolder& holder, bool record_lengths) const override {
            auto result = NormalBatchStreamProcessor::gatherModelInput(groups, holder, record_lengths);
            if (!result.ok()) {
                return result.status();
            }
            auto& inputs = result.value();
            std::reverse(inputs.kv_cache_group_tags.begin(), inputs.kv_cache_group_tags.end());
            inputs.kv_cache_block_id        = inputs.kv_cache_block_id.flip({0});
            inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.flip({0});
            inputs.kv_cache_group_types     = inputs.kv_cache_group_types.flip({0});
            inputs.kv_cache_update_mapping  = mapping_;
            return result;
        }

    private:
        torch::Tensor mapping_;
    };
    struct StopBeforeSampling {};

    ModelConfig model;
    model.num_layers                          = 2;
    model.max_seq_len                         = 128;
    model.vocab_size                          = 16;
    model.input_vocab_size                    = 16;
    model.hidden_size                         = 4;
    model.attn_config.head_num                = 1;
    model.attn_config.kv_head_num             = 1;
    model.attn_config.size_per_head           = 4;
    model.attn_config.tokens_per_block        = 2;
    model.attn_config.kernel_tokens_per_block = 2;
    CacheConfig config;
    config.layer_num          = 2;
    config.seq_size_per_block = 2;
    config.dtype              = DataType::TYPE_FP16;
    config.fromGroupedSpecs({test::makeResolvedMhaSpec(config.dtype, 1, 4, 2, "first"),
                             test::makeResolvedMhaSpec(config.dtype, 1, 4, 2, "second")},
                            {{0}, {1}},
                            {CacheGroupType::FULL, CacheGroupType::FULL});
    config.finalizeBlockNums(4, RuntimeConfig{});
    auto manager = std::make_shared<KVCacheManager>(config);
    ASSERT_TRUE(manager->init());

    auto blockBytes = [&](int layer, const std::string& tag, int block) {
        auto addr = manager->convertIndexToAddr(layer, tag, block);
        return torch::from_blob(addr.kv_addr,
                                {static_cast<int64_t>(config.group(tag).kvBlockStrideBytes())},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    };
    auto first_src  = blockBytes(0, "first", 1);
    auto first_dst  = blockBytes(0, "first", 2);
    auto second_src = blockBytes(1, "second", 1);
    auto second_dst = blockBytes(1, "second", 2);
    first_src.fill_(11);
    second_src.fill_(22);

    EngineInitParams params;
    params.model_id      = 0;
    params.model_config_ = model;
    params.py_model      = py::none();
    NormalExecutor executor(params, manager, false);
    bool           reached_model = false;
    executor.setModel(std::make_unique<MockModel>(model.vocab_size, [&](const GptModelInputs& inputs) {
        reached_model = true;
        EXPECT_EQ(inputs.kv_cache_group_tags, (std::vector<std::string>{"second", "first"}));
        throw StopBeforeSampling{};
    }));

    for (const bool invalid_row : {false, true}) {
        SCOPED_TRACE(invalid_row);
        first_dst.fill_(33);
        second_dst.fill_(44);
        reached_model = false;
        auto mapping  = invalid_row ? torch::tensor({0, 1, 2, 2, 1, 2}, torch::kInt32).reshape({2, 3}) :
                                      torch::tensor({0, 1, 2}, torch::kInt32).reshape({1, 3});
        executor.setBatchProcessor(std::make_unique<CopyPayloadProcessor>(model, config, mapping));
        auto query                   = std::make_shared<GenerateInput>();
        query->input_ids             = torch::tensor({1, 2, 3}, torch::kInt32);
        query->generate_config       = std::make_shared<GenerateConfig>();
        query->need_release_resource = false;
        auto stream = std::make_shared<NormalGenerateStream>(query, model, RuntimeConfig{}, ResourceContext{}, nullptr);
        BatchKVCacheResource resource;
        resource.resetBatchSize(1);
        resource.initGroups(config.topologyPtr());
        resource.mutableBlockIds(0, "first").assign({1, 2});
        resource.mutableBlockIds(0, "second").assign({1, 2});
        stream->setKVCache(resource);
        if (invalid_row) {
            EXPECT_ANY_THROW((void)executor.process(ScheduleOutput{{stream}}));
            EXPECT_FALSE(reached_model);
        } else {
            EXPECT_THROW((void)executor.process(ScheduleOutput{{stream}}), StopBeforeSampling);
            EXPECT_TRUE(reached_model);
        }
        runtimeSyncAndCheck();
        EXPECT_TRUE(first_src.cpu().eq(11).all().item<bool>());
        EXPECT_TRUE(second_src.cpu().eq(22).all().item<bool>());
        EXPECT_TRUE(first_dst.cpu().eq(33).all().item<bool>());
        EXPECT_TRUE(second_dst.cpu().eq(invalid_row ? 44 : 22).all().item<bool>());
    }
}


TEST_F(NormalEngineTest, testEnqueueMultiplePreservesSpeculativeReserve) {
    auto engine = createMockEngine(CustomConfig{});
    // Exercise admission without model execution racing the assertions.
    ASSERT_TRUE(engine->stop().ok());
    for (const int reserve : {3, 9}) {
        engine->reserve_step_ = reserve;
        std::vector<std::shared_ptr<GenerateInput>> inputs;
        for (int i = 0; i < 2; ++i) {
            auto input = std::make_shared<GenerateInput>();
            input->request_id = i;
            input->input_ids = torch::tensor({1, 2}, torch::kInt32);
            input->generate_config = std::make_shared<GenerateConfig>();
            input->generate_config->max_new_tokens = 2;
            inputs.push_back(input);
        }
        const auto [accepted, streams] = engine->enqueueMultiple(inputs);
        ASSERT_EQ(streams.size(), inputs.size());
        ASSERT_EQ(accepted.size(), inputs.size());
        for (size_t i = 0; i < streams.size(); ++i) {
            EXPECT_TRUE(accepted[i]);
            EXPECT_EQ(streams[i]->reserveStep(), reserve);
            EXPECT_EQ(streams[i]->getCompleteTokenIds()->totalSeqLength(), streams[i]->seqLength() + reserve);
        }
    }
}

TEST_F(NormalEngineTest, testDecodeWarmupReserveTokensAreConvertedToBlocksAfterAddition) {
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/7, /*reserve_tokens=*/1, /*tokens_per_block=*/8), 1u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/8, /*reserve_tokens=*/1, /*tokens_per_block=*/8), 2u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/7, /*reserve_tokens=*/9, /*tokens_per_block=*/8), 2u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/9, /*reserve_tokens=*/8, /*tokens_per_block=*/8), 3u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/0, /*reserve_tokens=*/0, /*tokens_per_block=*/8), 0u);
    EXPECT_EQ(NormalEngine::warmUpReservedBlockCount(/*seq_len=*/8, /*reserve_tokens=*/0, /*tokens_per_block=*/8), 1u);
    EXPECT_ANY_THROW(
        NormalEngine::warmUpReservedBlockCount(/*seq_len=*/1, /*reserve_tokens=*/1, /*tokens_per_block=*/0));
    EXPECT_ANY_THROW(NormalEngine::warmUpReservedBlockCount(
        std::numeric_limits<size_t>::max(), /*reserve_tokens=*/1, /*tokens_per_block=*/8));
}

TEST(NormalEnginePolicyTest, testBatchDecodeSchedulerCannotSuppressMultiDpMtpFakePrefill) {
    EXPECT_FALSE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/true, /*use_batch_decode_scheduler=*/true, /*dp_size=*/2));
    EXPECT_FALSE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/false, /*use_batch_decode_scheduler=*/true, /*dp_size=*/1));
    EXPECT_TRUE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/false, /*use_batch_decode_scheduler=*/true, /*dp_size=*/2));
    EXPECT_TRUE(NormalEngine::shouldAddMtpFakePrefill(
        /*has_prefill=*/false, /*use_batch_decode_scheduler=*/false, /*dp_size=*/1));
}

TEST_F(NormalEngineTest, testMultiDpSpeculativeFakeStreamsPreserveBothPhases) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    /** Exercise padding on a stopped engine without starting distributed model communication. */
    engine->parallelism_config.dp_size   = 2;
    engine->parallelism_config.role_type = RoleType::PDFUSION;
    engine->pd_sep_config.role_type      = RoleType::PDFUSION;
    engine->sp_config.gen_num_per_cycle  = 3;
    EngineInitParams proposal_params;
    proposal_params.model_id      = 0;
    proposal_params.model_config_ = engine->model_config_;

    for (const auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        engine->sp_config.type    = type;
        proposal_params.sp_config = engine->sp_config;
        engine->propose_params_   = makeLocalProposalParams(proposal_params);
        for (const bool batch_decode : {false, true}) {
            engine->runtime_config.use_batch_decode_scheduler = batch_decode;
            for (const int phases : {0, 1, 2, 3}) {
                SCOPED_TRACE(::testing::Message() << "type=" << static_cast<int>(type)
                                                  << " batch_decode=" << batch_decode << " phases=" << phases);
                const bool                   has_prefill = (phases & 1) != 0;
                const bool                   has_decode  = (phases & 2) != 0;
                std::list<GenerateStreamPtr> streams;
                for (const bool context : {true, false}) {
                    if (context ? !has_prefill : !has_decode) {
                        continue;
                    }
                    auto query                             = std::make_shared<GenerateInput>();
                    query->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
                    query->generate_config                 = std::make_shared<GenerateConfig>();
                    query->generate_config->max_new_tokens = 2;
                    auto stream                            = engine->makeStream(query);
                    ASSERT_FALSE(stream->hasError());
                    stream->setIsContextStream(context);
                    streams.push_back(stream);
                }
                const auto original_streams = streams;
                engine->mayAddFakeStream(streams);
                ASSERT_EQ(streams.size(), 2u);
                auto next = streams.begin();
                for (const auto& stream : original_streams) {
                    EXPECT_EQ(*next++, stream);
                }
                if (!has_prefill) {
                    EXPECT_TRUE((*next)->isFakeStream());
                    EXPECT_TRUE((*next)->isContextStream());
                    ++next;
                }
                if (!has_decode) {
                    EXPECT_TRUE((*next)->isFakeStream());
                    EXPECT_FALSE((*next)->isContextStream());
                    ASSERT_NE((*next)->getSPOutputBuffer(), nullptr);
                    EXPECT_EQ((*next)->getSPOutputBuffer()->propose_step, 3);
                    ++next;
                }
                EXPECT_EQ(next, streams.end());
                const auto padded_streams = streams;
                engine->mayAddFakeStream(streams);
                EXPECT_EQ(streams, padded_streams);
            }
        }
    }
}

TEST_F(NormalEngineTest, testPpFakeStreamsOnlyFillEmptyBatchWithoutLocalProposal) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    /** Model execution is stopped before selecting a PP stage that does not own the proposer. */
    engine->parallelism_config.pp_size  = 3;
    engine->parallelism_config.pp_rank  = 0;
    engine->parallelism_config.dp_size  = 2;
    engine->sp_config.gen_num_per_cycle = 3;
    ASSERT_EQ(engine->propose_params_, nullptr);

    for (const auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        engine->sp_config.type = type;
        for (const auto role : {RoleType::PREFILL, RoleType::DECODE, RoleType::PDFUSION}) {
            SCOPED_TRACE(::testing::Message()
                         << "type=" << static_cast<int>(type) << " role=" << static_cast<int>(role));
            engine->parallelism_config.role_type = role;
            engine->pd_sep_config.role_type      = role;
            std::list<GenerateStreamPtr> empty_batch;
            engine->mayAddFakeStream(empty_batch);
            ASSERT_EQ(empty_batch.size(), 1u);
            EXPECT_TRUE(empty_batch.front()->isFakeStream());
            EXPECT_EQ(empty_batch.front()->isContextStream(), role != RoleType::DECODE);
            if (role == RoleType::DECODE && type != SP_TYPE_NONE) {
                ASSERT_NE(empty_batch.front()->getSPOutputBuffer(), nullptr);
                EXPECT_EQ(empty_batch.front()->getSPOutputBuffer()->propose_step, 3);
            }

            for (const bool context : {true, false}) {
                if ((role == RoleType::PREFILL && !context) || (role == RoleType::DECODE && context)) {
                    continue;
                }
                auto query                             = std::make_shared<GenerateInput>();
                query->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
                query->generate_config                 = std::make_shared<GenerateConfig>();
                query->generate_config->max_new_tokens = 2;
                auto stream                            = engine->makeStream(query);
                ASSERT_FALSE(stream->hasError());
                stream->setIsContextStream(context);
                std::list<GenerateStreamPtr> real_batch{stream};
                engine->mayAddFakeStream(real_batch);
                ASSERT_EQ(real_batch.size(), 1u);
                EXPECT_EQ(real_batch.front(), stream);
                EXPECT_FALSE(real_batch.front()->isFakeStream());
            }
        }
    }
}

TEST_F(NormalEngineTest, testMtpRoleSpecificFakeStreamGuardsMixedBatches) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    engine->parallelism_config.dp_size  = 2;
    engine->sp_config.type              = SP_TYPE_MTP;
    engine->sp_config.gen_num_per_cycle = 3;
    EngineInitParams proposal_params;
    proposal_params.model_id      = 0;
    proposal_params.model_config_ = engine->model_config_;
    proposal_params.sp_config     = engine->sp_config;
    engine->propose_params_       = makeLocalProposalParams(proposal_params);

    auto make_phase_stream = [&](bool is_context) {
        auto query                             = std::make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 2;
        auto stream                            = engine->makeStream(query);
        EXPECT_FALSE(stream->hasError());
        stream->setIsContextStream(is_context);
        return stream;
    };

    engine->pd_sep_config.role_type = RoleType::PREFILL;
    auto decode_stream              = make_phase_stream(false);
    std::list<GenerateStreamPtr> prefill_role_decode_only{decode_stream};
    engine->mayAddFakeStream(prefill_role_decode_only);
    ASSERT_EQ(prefill_role_decode_only.size(), 2u);
    EXPECT_TRUE(prefill_role_decode_only.back()->isFakeStream());
    EXPECT_TRUE(prefill_role_decode_only.back()->isContextStream());

    auto                         prefill_stream = make_phase_stream(true);
    std::list<GenerateStreamPtr> prefill_role_has_prefill{prefill_stream};
    engine->mayAddFakeStream(prefill_role_has_prefill);
    ASSERT_EQ(prefill_role_has_prefill.size(), 1u);

    engine->pd_sep_config.role_type = RoleType::DECODE;
    std::list<GenerateStreamPtr> decode_role_prefill_only{prefill_stream};
    engine->mayAddFakeStream(decode_role_prefill_only);
    ASSERT_EQ(decode_role_prefill_only.size(), 2u);
    EXPECT_TRUE(decode_role_prefill_only.back()->isFakeStream());
    EXPECT_FALSE(decode_role_prefill_only.back()->isContextStream());

    std::list<GenerateStreamPtr> decode_role_has_decode{decode_stream};
    engine->mayAddFakeStream(decode_role_has_decode);
    ASSERT_EQ(decode_role_has_decode.size(), 1u);
}

TEST_F(NormalEngineTest, testPpStepRejectsBeforeFakePaddingAndDefersRetirementToScheduler) {
    /** Record the real pp_step output without launching PP communication or model work. */
    class RecordingExecutor: public Executor {
    public:
        absl::Status process(const ScheduleOutput& output, int64_t) override {
            calls.push_back(output);
            return absl::OkStatus();
        }

        std::vector<ScheduleOutput> calls;
    };

    for (const int dp_size : {1, 2}) {
        for (const auto type : {SP_TYPE_NONE, SP_TYPE_MTP}) {
            SCOPED_TRACE(::testing::Message() << "dp_size=" << dp_size << " type=" << static_cast<int>(type));
            auto engine = createMockEngine(CustomConfig{});
            ASSERT_TRUE(engine->stop().ok());
            engine->parallelism_config.pp_size    = 2;
            engine->parallelism_config.pp_rank    = 0;
            engine->parallelism_config.dp_size    = dp_size;
            engine->parallelism_config.world_size = 2 * dp_size;

            engine->sp_config.type              = type;
            engine->sp_config.gen_num_per_cycle = 3;
            engine->scheduler_ = std::make_unique<PPScheduler>(
                engine->runtime_config,
                engine->model_config_,
                engine->pd_sep_config,
                engine->parallelism_config,
                engine->sp_config,
                engine->resource_context_.cache_manager);
            auto  executor = std::make_unique<RecordingExecutor>();
            auto* recorded = executor.get();
            engine->executor_ = std::move(executor);

            auto query                             = std::make_shared<GenerateInput>();
            query->request_id                      = 101;
            query->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
            query->generate_config                 = std::make_shared<GenerateConfig>();
            query->generate_config->max_new_tokens = 2;
            query->generate_config->calculate_loss = 1;
            auto rejected                          = engine->makeStream(query);
            ASSERT_FALSE(rejected->hasError());
            ASSERT_TRUE(engine->scheduler_->enqueue(rejected).ok());

            ASSERT_TRUE(engine->pp_step().ok());
            ASSERT_EQ(recorded->calls.size(), 1u);
            const auto& first = recorded->calls[0];
            EXPECT_TRUE(first.finished_request_ids.empty());
            if (dp_size > 1) {
                ASSERT_EQ(first.streams.size(), 1u);
                EXPECT_TRUE(first.streams.front()->isFakeStream());
                EXPECT_TRUE(first.streams.front()->isContextStream());
                EXPECT_NE(first.streams.front(), rejected);
            } else {
                EXPECT_TRUE(first.streams.empty());
            }
            ASSERT_EQ(rejected->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_FALSE(rejected->isPPInflight());
            EXPECT_FALSE(rejected->nextOutput().ok());
            EXPECT_EQ(rejected->getStatus(), StreamState::RUNNING);
            EXPECT_GT(rejected->curBlocksNum(), 0u);
            EXPECT_FALSE(rejected->streamCacheResource().isResourceReleased());

            /** The next real scheduling round owns KV release and downstream state retirement. */
            ASSERT_TRUE(engine->pp_step().ok());
            ASSERT_EQ(recorded->calls.size(), 2u);
            EXPECT_EQ(recorded->calls[1].finished_request_ids, std::vector<int64_t>{101});
            EXPECT_EQ(rejected->getStatus(), StreamState::FINISHED);
            EXPECT_TRUE(rejected->streamCacheResource().isResourceReleased());
            EXPECT_TRUE(engine->scheduler_->empty());

            auto healthy_query                            = std::make_shared<GenerateInput>();
            healthy_query->request_id                      = 202;
            healthy_query->input_ids                       = torch::tensor({3, 4}, torch::kInt32);
            healthy_query->generate_config                 = std::make_shared<GenerateConfig>();
            healthy_query->generate_config->max_new_tokens = 2;
            auto healthy                                  = engine->makeStream(healthy_query);
            ASSERT_TRUE(engine->scheduler_->enqueue(healthy).ok());
            ASSERT_TRUE(engine->pp_step().ok());
            ASSERT_EQ(recorded->calls.size(), 3u);
            EXPECT_EQ(recorded->calls[2].streams, std::list<GenerateStreamPtr>{healthy});
            EXPECT_TRUE(recorded->calls[2].finished_request_ids.empty());
            EXPECT_FALSE(healthy->hasError());
            EXPECT_TRUE(healthy->isPPInflight());

            healthy->reportEvent(StreamEvents::GenerateDone);
            healthy->clearPPInflight();
            ASSERT_TRUE(engine->scheduler_->schedule().ok());
            engine->executor_.reset();
        }
    }
}

TEST_F(NormalEngineTest, testPrefillOnlyReservesRealKvForPpDraftAlignment) {
    struct ReserveCase {
        int             pp_size;
        int             dp_size;
        SpeculativeType sp_type;
        size_t          prefill_reserve;
        size_t          fusion_reserve;
    };
    const ReserveCase cases[] = {
        {1, 2, SP_TYPE_MTP, 0, 0},
        {1, 2, SP_TYPE_EAGLE, 0, 0},
        {1, 2, SP_TYPE_DSPARK, 0, 0},
        {3, 1, SP_TYPE_MTP, 0, 0},
        {3, 1, SP_TYPE_EAGLE, 0, 0},
        {3, 1, SP_TYPE_DSPARK, 0, 0},
        {3, 2, SP_TYPE_NONE, 0, 0},
        {3, 2, SP_TYPE_MTP, 7, 7},
        {3, 2, SP_TYPE_EAGLE, 7, 7},
        {3, 2, SP_TYPE_DSPARK, 9, 9},
    };
    for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
        CustomConfig config;
        config.role_type        = role;
        config.tokens_per_block = 8;
        auto engine             = createMockEngine(config);
        ASSERT_TRUE(engine->stop().ok());
        ASSERT_EQ(engine->propose_params_, nullptr);
        for (const auto& test_case : cases) {
            SCOPED_TRACE(testing::Message() << "role=" << role << ", PP=" << test_case.pp_size
                                            << ", DP=" << test_case.dp_size << ", type=" << test_case.sp_type);
            /** Stage 0 must reserve from global SP config even though it has no local proposer. */
            EngineInitParams params;
            params.parallelism_config.pp_size  = test_case.pp_size;
            params.parallelism_config.dp_size  = test_case.dp_size;
            params.pd_sep_config.role_type     = role;
            params.sp_config.type              = test_case.sp_type;
            params.sp_config.gen_num_per_cycle = 3;
            engine->parallelism_config         = params.parallelism_config;
            engine->sp_config                  = params.sp_config;
            engine->reserve_step_              = NormalEngine::calculateReserveStep(params);
            const auto expected_reserve =
                role == RoleType::PREFILL ? test_case.prefill_reserve : test_case.fusion_reserve;
            EXPECT_EQ(engine->reserveStepForStream(false), engine->reserve_step_);
            for (int extra : {0, 1}) {
                /** Test exactly at a block boundary and one token beyond it. */
                const int prompt_length                = 8 - static_cast<int>(expected_reserve % 8) + extra;
                auto      query                        = std::make_shared<GenerateInput>();
                query->input_ids                       = torch::arange(1, prompt_length + 1, torch::kInt32);
                query->generate_config                 = std::make_shared<GenerateConfig>();
                query->generate_config->max_new_tokens = 0;
                auto stream                            = engine->makeStream(query);
                ASSERT_FALSE(stream->hasError());
                EXPECT_EQ(stream->reserveStep(), expected_reserve);
                EXPECT_EQ(stream->completeTokenIdsPtr()->getReserveStep(), expected_reserve);
                const auto status = stream->streamCacheResource().initKVBlock();
                ASSERT_TRUE(status.ok()) << status.ToString();
                EXPECT_EQ(stream->curBlocksNum(), expected_reserve / 8 + 1 + extra);
            }
        }
    }
}

TEST_F(NormalEngineTest, testMakeStreamReservesKVBeforeEnqueue) {
    struct ReserveCase {
        const char* name;
        int         engine_reserve;
        int         prompt_length;
        bool        prefill_only;
        size_t      expected_blocks;
    };
    const ReserveCase cases[] = {
        {"none_boundary", 0, 8, false, 1},
        {"none_cross_boundary", 0, 9, false, 2},
        {"MTP_boundary", 5, 3, false, 1},
        {"MTP_cross_boundary", 5, 4, false, 2},
        {"DSpARK", 12, 7, false, 3},
        {"prefill_only_boundary", 12, 8, true, 1},
        {"prefill_only_cross_boundary", 12, 9, true, 2},
    };

    for (bool prefill_only : {false, true}) {
        SCOPED_TRACE(testing::Message() << "prefill_only=" << prefill_only);
        CustomConfig config;
        config.role_type        = prefill_only ? RoleType::PREFILL : RoleType::DECODE;
        config.tokens_per_block = 8;
        auto engine             = createMockEngine(config);
        ASSERT_TRUE(engine->stop().ok());
        ASSERT_EQ(engine->getCacheManager()->cacheConfig().seq_size_per_block, 8u);

        for (const auto& test_case : cases) {
            if (test_case.prefill_only != prefill_only) {
                continue;
            }
            SCOPED_TRACE(test_case.name);
            // Inject the constructor's reserve into the real engine after joining its loop;
            // no speculative executor is needed to exercise pre-enqueue KV allocation.
            engine->reserve_step_                  = test_case.engine_reserve;
            auto query                             = make_shared<GenerateInput>();
            query->input_ids                       = torch::arange(1, test_case.prompt_length + 1, torch::kInt32);
            query->generate_config                 = make_shared<GenerateConfig>();
            query->generate_config->max_new_tokens = prefill_only ? 0 : 1;

            auto stream = engine->makeStream(query);
            ASSERT_NE(stream, nullptr);
            ASSERT_FALSE(stream->hasError());
            ASSERT_EQ(stream->seqLength(), test_case.prompt_length);
            ASSERT_EQ(stream->curBlocksNum(), 0u);
            const size_t expected_reserve = prefill_only ? 0 : test_case.engine_reserve;
            EXPECT_EQ(stream->reserveStep(), expected_reserve);
            EXPECT_EQ(stream->completeTokenIdsPtr()->getReserveStep(), expected_reserve);
            EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);

            // Match DecodeRpcServer's allocation before P/D handoff and enqueue.
            const auto status = stream->streamCacheResource().initKVBlock();
            ASSERT_TRUE(status.ok()) << status.ToString();
            EXPECT_EQ(stream->curBlocksNum(), test_case.expected_blocks);
            EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
        }
    }
}

TEST(NormalEnginePolicyTest, testEmptyBatchEarlyReturnPreservesRequiredAlignment) {
    EXPECT_TRUE(NormalEngine::shouldEarlyReturnEmptyBatch(
        /*streams_empty=*/true, /*tp_size=*/1));
    EXPECT_FALSE(NormalEngine::shouldEarlyReturnEmptyBatch(
        /*streams_empty=*/true, /*tp_size=*/2));
    EXPECT_FALSE(NormalEngine::shouldEarlyReturnEmptyBatch(
        /*streams_empty=*/false, /*tp_size=*/1));
}

TEST_F(NormalEngineTest, testWarmUpInputLengthAccountsForReserve) {
    EXPECT_EQ(warmUpInputLength(64, 0), 63u);
    EXPECT_EQ(warmUpInputLength(64, 17), 47u);
    EXPECT_ANY_THROW((void)warmUpInputLength(1, 0));
    EXPECT_ANY_THROW((void)warmUpInputLength(17, 17));
}

TEST_F(NormalEngineTest, testDecodeWarmupUsesWarmupCacheTopology) {
    CustomConfig config;
    config.warm_up = true;

    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params           = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
    params.pd_sep_config.role_type = RoleType::DECODE;

    bool saw_decode_warmup             = false;
    NormalExecutor::test_model_factory = [&](const GptModelInitParams&) {
        return std::make_unique<MockModel>(model_config.vocab_size, [&](const GptModelInputs& inputs) {
            if (!inputs.warmup) {
                return;
            }
            saw_decode_warmup = true;
            EXPECT_EQ(inputs.kv_cache_group_tags, (std::vector<std::string>{"full"}));
            ASSERT_TRUE(inputs.kv_cache_block_id.defined());
            ASSERT_TRUE(inputs.kv_cache_kernel_block_id.defined());
            EXPECT_EQ(inputs.kv_cache_block_id.size(0), 1);
            EXPECT_EQ(inputs.kv_cache_kernel_block_id.size(0), 1);
        });
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    auto engine = std::make_shared<NormalEngine>(params, nullptr);

    EXPECT_TRUE(saw_decode_warmup);
}

TEST_F(NormalEngineTest, testCacheManagerInitFailureDoesNotPublishPartialState) {
    ModelConfig model;
    model.num_layers                          = 1;
    model.attn_config.head_num                = 1;
    model.attn_config.kv_head_num             = 1;
    model.attn_config.size_per_head           = 1;
    model.attn_config.tokens_per_block        = 1;
    model.attn_config.kernel_tokens_per_block = 1;
    model.kv_cache_spec_descs                 = {{{"default", KVCacheSpecType::MultiHeadAttention}}};
    const auto config                         = CacheConfigCreator::createWarmupConfig(model, {});

    auto            previous  = std::make_shared<KVCacheManager>(config, /*warmup=*/true);
    auto            candidate = std::make_shared<KVCacheManager>(config, /*warmup=*/true);
    ResourceContext resource_context;
    resource_context.cache_manager = previous;
    resource_context.role_type     = RoleType::PREFILL;
    int group_num                  = 17;

    EXPECT_ANY_THROW(NormalEngine::initializeAndPublishCacheManager(
        resource_context, group_num, RoleType::DECODE, candidate, [](KVCacheManager&) { return false; }));
    EXPECT_EQ(resource_context.cache_manager, previous);
    EXPECT_EQ(resource_context.role_type, RoleType::PREFILL);
    EXPECT_EQ(group_num, 17);
}

TEST_F(NormalEngineTest, testRejectGenerationPrefillWithSpeculativeBeforeRunnerCreation) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.hw_kernel_config.enable_cuda_graph                        = true;
    params.hw_kernel_config.generation_prefill_capture_token_buckets = {8, 16};
    params.parallelism_config.role_type                              = RoleType::PDFUSION;
    params.pd_sep_config.role_type                                   = RoleType::PDFUSION;

    // Exercise the real constructor, not just the wrapper ownership predicate.
    // Both the configured execution mode and a supplied propose model must
    // reject the combination before warmup, KV allocation or runner creation.
    for (const auto speculative_type : {SP_TYPE_MTP, SP_TYPE_DSPARK, SP_TYPE_NONE}) {
        for (const bool has_propose_model : {false, true}) {
            if (speculative_type == SP_TYPE_NONE && !has_propose_model) {
                continue;
            }
            SCOPED_TRACE(::testing::Message() << "speculative_type=" << static_cast<int>(speculative_type)
                                              << " has_propose_model=" << has_propose_model);
            params.sp_config.type = speculative_type;
            auto propose_params =
                has_propose_model ? std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, 2) : nullptr;
            try {
                NormalEngine engine(params, std::move(propose_params));
                FAIL() << "explicit generation-prefill/speculative combination must fail initialization";
            } catch (const std::exception& error) {
                EXPECT_NE(std::string(error.what())
                              .find("GENERATION_PREFILL_CAPTURE_CONFIG does not support speculative execution"),
                          std::string::npos)
                    << error.what();
            }
        }
    }
}

TEST_F(NormalEngineTest, testRejectMismatchedSpeculativeProposalBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.runtime_config.warm_up = false;

    const auto check_error = [&](SpeculativeType config_type,
                                 int64_t         config_gamma,
                                 SpeculativeType proposal_type,
                                 size_t          proposal_gamma,
                                 const char*     expected) {
        params.sp_config.type              = config_type;
        params.sp_config.gen_num_per_cycle = config_gamma;
        try {
            NormalEngine engine(params, std::make_unique<ProposeModelEngineInitParams>(proposal_type, proposal_gamma));
            FAIL() << "mismatched speculative parameters must fail initialization";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find(expected), std::string::npos) << error.what();
        }
    };
    check_error(SP_TYPE_MTP, 2, SP_TYPE_EAGLE, 2, "speculative type mismatch");
    check_error(SP_TYPE_MTP, 2, SP_TYPE_MTP, 3, "speculative gamma mismatch");
    check_error(SP_TYPE_MTP, -1, SP_TYPE_MTP, 2, "speculative gen_num_per_cycle must be non-negative");
}

TEST_F(NormalEngineTest, testSm120DecodeRejectsCudaGraphBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);

    // DECODE role: a resolved fp8_fp4_a2a_decode backend with CUDA graphs enabled
    // must fail in the constructor, before warmup or graph capture.
    params.model_config_.model_type           = "deepseek_v4";
    params.moe_config.moe_strategy            = "fp8_fp4_a2a_decode";
    params.parallelism_config.role_type       = RoleType::DECODE;
    params.pd_sep_config.role_type            = RoleType::DECODE;
    params.parallelism_config.pp_size         = 1;
    params.parallelism_config.tp_size         = 1;
    params.parallelism_config.dp_size         = 4;
    params.parallelism_config.ep_size         = 4;
    params.parallelism_config.world_size      = 4;
    params.hw_kernel_config.enable_cuda_graph = true;
    params.runtime_config.warm_up             = true;

    try {
        NormalEngine engine(params, nullptr);
        FAIL() << "fp8_fp4_a2a_decode with CUDA graphs must fail initialization";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("fp8_fp4_a2a_decode"), std::string::npos) << error.what();
        EXPECT_NE(std::string(error.what()).find("eager execution"), std::string::npos) << error.what();
    }

    // Speculative (MTP) PDFUSION passes the phase-policy check and must still
    // be rejected by the eager-only check before warmup.
    params.parallelism_config.role_type = RoleType::PDFUSION;
    params.pd_sep_config.role_type      = RoleType::PDFUSION;
    params.sp_config.type               = SP_TYPE_MTP;

    try {
        NormalEngine engine(params, nullptr);
        FAIL() << "speculative fp8_fp4_a2a_decode PDFUSION with CUDA graphs must fail initialization";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("fp8_fp4_a2a_decode"), std::string::npos) << error.what();
        EXPECT_NE(std::string(error.what()).find("eager execution"), std::string::npos) << error.what();
    }
}

TEST_F(NormalEngineTest, testSm120DecodeRejectsNonMtpFusedProfileBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);

    // Reject non-speculative fp8_fp4_a2a_decode PDFUSION (PP1/TP1, DP=EP=world>1)
    // in the constructor before warmup or CUDA-graph capture, regardless of model_type.
    params.moe_config.moe_strategy       = "fp8_fp4_a2a_decode";
    params.parallelism_config.role_type  = RoleType::PDFUSION;
    params.pd_sep_config.role_type       = RoleType::PDFUSION;
    params.parallelism_config.pp_size    = 1;
    params.parallelism_config.tp_size    = 1;
    params.parallelism_config.dp_size    = 4;
    params.parallelism_config.ep_size    = 4;
    params.parallelism_config.world_size = 4;
    params.runtime_config.warm_up        = true;

    for (const char* model_type : {"deepseek_v4", "qwen3"}) {
        params.model_config_.model_type = model_type;
        for (const auto spec_type : {SP_TYPE_NONE, SP_TYPE_VANILLA, SP_TYPE_EAGLE3, SP_TYPE_DETERMINISTIC}) {
            params.sp_config.type = spec_type;
            for (const bool enable_cuda_graph : {false, true}) {
                SCOPED_TRACE(::testing::Message()
                             << "model_type=" << model_type << " sp_type=" << static_cast<int>(spec_type)
                             << " enable_cuda_graph=" << enable_cuda_graph);
                params.hw_kernel_config.enable_cuda_graph = enable_cuda_graph;
                try {
                    NormalEngine engine(params, nullptr);
                    FAIL() << "fp8_fp4_a2a_decode PDFUSION without phase-padding speculation must fail initialization";
                } catch (const std::exception& error) {
                    EXPECT_NE(std::string(error.what()).find("fp8_fp4_a2a_decode"), std::string::npos) << error.what();
                    EXPECT_NE(std::string(error.what()).find("separate PREFILL/DECODE roles"), std::string::npos)
                        << error.what();
                }
            }
        }
    }
}

TEST_F(NormalEngineTest, testSm120DecodeRejectsMixedTpBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);

    params.moe_config.moe_strategy                     = "fp8_fp4_a2a_decode";
    params.parallelism_config.role_type                = RoleType::DECODE;
    params.pd_sep_config.role_type                     = RoleType::DECODE;
    params.parallelism_config.pp_size                  = 1;
    params.parallelism_config.tp_size                  = 2;
    params.parallelism_config.dp_size                  = 2;
    params.parallelism_config.ep_size                  = 4;
    params.parallelism_config.world_size               = 4;
    params.parallelism_config.prefill_cp_config.method = CPRotateMethod::DISABLED;
    params.hw_kernel_config.enable_cuda_graph          = false;
    params.runtime_config.warm_up                      = true;

    for (const char* model_type : {"deepseek_v4", "qwen3"}) {
        SCOPED_TRACE(::testing::Message() << "model_type=" << model_type);
        params.model_config_.model_type = model_type;
        try {
            NormalEngine engine(params, nullptr);
            FAIL() << "fp8_fp4_a2a_decode with mixed TP>1 must fail initialization";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("fp8_fp4_a2a_decode"), std::string::npos) << error.what();
            EXPECT_NE(std::string(error.what()).find("tp_size=1"), std::string::npos) << error.what();
        }
    }
}

TEST_F(NormalEngineTest, testSm120CpPrefillRejectsCudaGraphBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);

    // CP4 PREFILL: the startup gate resolves auto to fp8_fp4_ep_gather_reduce, whose
    // pure context-parallel executor refuses graph capture and graph warmup.
    // With CUDA graphs enabled the constructor must fail before warmup.
    params.model_config_.model_type                    = "deepseek_v4";
    params.moe_config.moe_strategy                     = "fp8_fp4_ep_gather_reduce";
    params.parallelism_config.role_type                = RoleType::PREFILL;
    params.pd_sep_config.role_type                     = RoleType::PREFILL;
    params.parallelism_config.pp_size                  = 1;
    params.parallelism_config.tp_size                  = 4;
    params.parallelism_config.dp_size                  = 1;
    params.parallelism_config.ep_size                  = 4;
    params.parallelism_config.world_size               = 4;
    params.parallelism_config.prefill_cp_config.method = CPRotateMethod::ALL_GATHER;
    params.hw_kernel_config.enable_cuda_graph          = true;
    params.runtime_config.warm_up                      = true;

    for (const auto spec_type : {SP_TYPE_NONE, SP_TYPE_MTP}) {
        SCOPED_TRACE(::testing::Message() << "sp_type=" << static_cast<int>(spec_type));
        params.sp_config.type = spec_type;
        try {
            NormalEngine engine(params, nullptr);
            FAIL() << "fp8_fp4_ep_gather_reduce CP4 prefill with CUDA graphs must fail initialization";
        } catch (const std::exception& error) {
            EXPECT_NE(std::string(error.what()).find("fp8_fp4_ep_gather_reduce CP4 prefill"), std::string::npos)
                << error.what();
            EXPECT_NE(std::string(error.what()).find("enable_cuda_graph=false"), std::string::npos) << error.what();
        }
    }
}

TEST_F(NormalEngineTest, testMtpFusedStepPadsMissingPhases) {
    auto engine = createMockEngine(CustomConfig{});
    // Stop joins the engine and releases the executor while retaining the
    // resource context; makeStream/mayAddFakeStream only need the retained
    // cache manager and configs.
    ASSERT_TRUE(engine->stop().ok());
    ASSERT_FALSE(engine->running_);
    ASSERT_EQ(engine->executor_, nullptr);
    ASSERT_NE(engine->resource_context_.cache_manager, nullptr);

    // Install an active-MTP proposal only inside this test. The guard restores
    // the original proposal and configs before the engine is destroyed.
    struct EngineStateGuard {
        NormalEngine*                                 engine;
        std::unique_ptr<ProposeModelEngineInitParams> saved_propose;
        SpeculativeExecutionConfig                    saved_sp;
        ParallelismConfig                             saved_parallelism;
        PDSepConfig                                   saved_pd_sep;
        RuntimeConfig                                 saved_runtime;
        ~EngineStateGuard() {
            engine->sp_config          = saved_sp;
            engine->parallelism_config = saved_parallelism;
            engine->pd_sep_config      = saved_pd_sep;
            engine->runtime_config     = saved_runtime;
            engine->propose_params_    = std::move(saved_propose);
        }
    } guard{engine.get(),
            std::move(engine->propose_params_),
            engine->sp_config,
            engine->parallelism_config,
            engine->pd_sep_config,
            engine->runtime_config};

    ModelConfig   draft_model_config;
    RuntimeConfig draft_runtime_config;
    KVCacheConfig draft_kv_cache_config;
    auto          draft_params =
        createEngineInitParams(CustomConfig{}, draft_model_config, draft_runtime_config, draft_kv_cache_config);
    auto mtp_params = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
    mtp_params->push_back(std::make_unique<EngineInitParams>(std::move(draft_params)));
    engine->propose_params_ = std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, 2, std::move(mtp_params));
    engine->sp_config.type  = SP_TYPE_MTP;
    engine->sp_config.gen_num_per_cycle = 2;
    engine->pd_sep_config.role_type     = RoleType::PDFUSION;

    const int64_t hidden_width = engine->model_config_.hidden_size * engine->model_config_.hc_mult;

    auto makeRealStream = [&](bool context) {
        auto input                             = make_shared<GenerateInput>();
        input->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
        input->generate_config                 = make_shared<GenerateConfig>();
        input->generate_config->max_new_tokens = 8;
        auto stream                            = engine->makeStream(input);
        EXPECT_NE(stream, nullptr);
        EXPECT_FALSE(stream->hasError());
        stream->setIsContextStream(context);
        return stream;
    };

    for (const int64_t dp_size : {int64_t{1}, int64_t{4}}) {
        for (const bool bds : {false, true}) {
            engine->parallelism_config.dp_size                = dp_size;
            engine->runtime_config.use_batch_decode_scheduler = bds;
            for (const bool has_prefill : {false, true}) {
                for (const bool has_decode : {false, true}) {
                    SCOPED_TRACE(::testing::Message() << "dp_size=" << dp_size << " bds=" << bds << " has_prefill="
                                                      << has_prefill << " has_decode=" << has_decode);
                    std::list<GenerateStreamPtr>               streams;
                    std::vector<GenerateStreamPtr>             originals;
                    std::vector<std::weak_ptr<GenerateStream>> weak_refs;
                    if (has_prefill) {
                        originals.push_back(makeRealStream(true));
                    }
                    if (has_decode) {
                        originals.push_back(makeRealStream(false));
                    }
                    for (const auto& stream : originals) {
                        streams.push_back(stream);
                    }

                    engine->mayAddFakeStream(streams);

                    // Original streams keep their order at the head of the list.
                    auto it = streams.begin();
                    for (const auto& original : originals) {
                        ASSERT_NE(it, streams.end());
                        EXPECT_EQ(it->get(), original.get());
                        ++it;
                    }
                    const size_t expect_prefill_fake = (!has_prefill && (!bds || dp_size > 1)) ? 1 : 0;
                    const size_t expect_decode_fake  = has_decode ? 0 : 1;
                    ASSERT_EQ(std::distance(it, streams.end()),
                              static_cast<long>(expect_prefill_fake + expect_decode_fake));

                    bool saw_prefill_fake = false;
                    bool saw_decode_fake  = false;
                    for (; it != streams.end(); ++it) {
                        const auto& fake = *it;
                        ASSERT_TRUE(fake->isFakeStream());
                        weak_refs.push_back(fake);
                        if (fake->isContextStream()) {
                            saw_prefill_fake = true;
                            EXPECT_EQ(fake->generateInput()->generate_config->max_new_tokens, 1);
                        } else {
                            saw_decode_fake = true;
                            EXPECT_EQ(fake->generateInput()->generate_config->max_new_tokens,
                                      engine->sp_config.gen_num_per_cycle);
                            const auto& mtp_state = fake->getMtpAsyncDeviceState();
                            ASSERT_TRUE(mtp_state.last_hidden_states_gpu.defined());
                            EXPECT_EQ(mtp_state.last_hidden_states_gpu.size(1), hidden_width);
                        }
                    }
                    EXPECT_EQ(saw_prefill_fake, expect_prefill_fake == 1);
                    EXPECT_EQ(saw_decode_fake, expect_decode_fake == 1);
                    if (dp_size == 4 && !has_prefill && !has_decode) {
                        EXPECT_TRUE(saw_prefill_fake);
                        EXPECT_TRUE(saw_decode_fake);
                    }

                    for (const auto& original : originals) {
                        weak_refs.push_back(original);
                    }
                    streams.clear();
                    originals.clear();
                    for (const auto& ref : weak_refs) {
                        EXPECT_TRUE(ref.expired());
                    }
                    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
                }
            }
        }
    }
}

TEST_F(NormalEngineTest, testPdRolesIgnoreGenerationPrefillWithOrWithoutSpeculativeConfig) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.hw_kernel_config.enable_cuda_graph                        = true;
    params.hw_kernel_config.generation_prefill_capture_token_buckets = {8, 16};
    params.runtime_config.warm_up                                    = false;
    params.sp_config.gen_num_per_cycle                               = 3;
    params.sp_config.sp_dspark_mask_token_id                         = model_config.vocab_size - 1;

    /** Keep the real constructor and complete local proposal parameters; no requests are submitted. */
    NormalExecutor::test_model_factory = [vocab = model_config.vocab_size](const GptModelInitParams&) {
        return std::make_unique<MockModel>(vocab);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    for (const auto role_type : {RoleType::PREFILL, RoleType::DECODE}) {
        for (const auto speculative_type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_DSPARK}) {
            SCOPED_TRACE(::testing::Message() << "role_type=" << static_cast<int>(role_type)
                                              << " speculative_type=" << static_cast<int>(speculative_type));
            params.parallelism_config.role_type = role_type;
            params.pd_sep_config.role_type      = role_type;
            params.sp_config.type               = speculative_type;
            auto         proposal = speculative_type == SP_TYPE_NONE ? nullptr : makeLocalProposalParams(params);
            NormalEngine engine(params, std::move(proposal));
            if (speculative_type == SP_TYPE_NONE) {
                ASSERT_NE(dynamic_cast<NormalExecutor*>(engine.executor_.get()), nullptr);
            } else {
                ASSERT_NE(dynamic_cast<MtpExecutor*>(engine.executor_.get()), nullptr);
            }
            const int expected_reserve = speculative_type == SP_TYPE_NONE   ? 0 :
                                         speculative_type == SP_TYPE_DSPARK ? 9 :
                                                                              4;
            EXPECT_EQ(engine.reserve_step_, expected_reserve);

            std::list<GenerateStreamPtr> streams;
            engine.mayAddFakeStream(streams);
            ASSERT_EQ(streams.size(), 1u);
            EXPECT_TRUE(streams.front()->isFakeStream());
            EXPECT_EQ(streams.front()->isContextStream(), role_type == RoleType::PREFILL);
            if (role_type == RoleType::DECODE && speculative_type != SP_TYPE_NONE) {
                const auto& buffer = streams.front()->getSPOutputBuffer();
                ASSERT_NE(buffer, nullptr);
                EXPECT_EQ(buffer->propose_step, 3);
            }
        }
    }
}

TEST_F(NormalEngineTest, testPrefillWarmUpUsesCachelessSingleInput) {
    CustomConfig config;
    config.warm_up = true;

    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);

    const KVCacheSpecDesc default_desc{"default", KVCacheSpecType::MultiHeadAttention};
    KVCacheSpecDesc       indexer_desc{"indexer_kv", KVCacheSpecType::OpaqueKV};
    indexer_desc.entry_dtype       = DataType::TYPE_UINT8;
    indexer_desc.entry_elems       = 132;  // 128 indexer bytes and one FP32 scale per token.
    indexer_desc.entry_count_mode  = OpaqueBlockEntryCountMode::KERNEL_BLOCK_COMPRESSED;
    indexer_desc.compression_ratio = 1;
    params.model_config_.kv_cache_spec_descs.assign(static_cast<size_t>(params.model_config_.num_layers),
                                                    {default_desc, indexer_desc});

    bool saw_cacheless_warmup          = false;
    NormalExecutor::test_model_factory = [&](const GptModelInitParams& init_params) {
        if (init_params.cache_manager == nullptr) {
            EXPECT_FALSE(init_params.kv_cache_layer_layout.has_value());
            return std::make_unique<MockModel>(model_config.vocab_size, [&](const GptModelInputs& inputs) {
                EXPECT_FALSE(saw_cacheless_warmup);
                saw_cacheless_warmup = true;
                EXPECT_TRUE(inputs.warmup);
                EXPECT_TRUE(inputs.kv_cache_group_tags.empty());
                EXPECT_FALSE(inputs.kv_cache_block_id.defined());
                EXPECT_FALSE(inputs.kv_cache_kernel_block_id.defined());
            });
        }
        return std::make_unique<MockModel>(model_config.vocab_size);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    auto engine = std::make_shared<NormalEngine>(params, nullptr);

    EXPECT_TRUE(saw_cacheless_warmup);
}

#if USING_CUDA
TEST_F(NormalEngineTest, testPpPrefillWarmupStaysCachelessWithGenerationGraphBuckets) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    autil::EnvGuard device_input("RTP_LLM_DEVICE_INPUT", "0");
    ModelConfig     model_config;
    RuntimeConfig   runtime_config;
    KVCacheConfig   kv_cache_config;
    auto            params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.runtime_config.warm_up                                      = true;
    params.runtime_config.fifo_scheduler_config.max_context_batch_size = 2;
    params.parallelism_config.pp_size                                  = 2;
    params.parallelism_config.world_size                               = 2;
    params.parallelism_config.pp_stage_layer_counts                    = {1, 1};
    params.parallelism_config.role_type                                = RoleType::PDFUSION;
    params.pd_sep_config.role_type                                     = RoleType::PDFUSION;
    params.hw_kernel_config.enable_cuda_graph                          = true;
    params.hw_kernel_config.generation_prefill_capture_token_buckets   = {8, 16};

    for (int stage : {0, 1}) {
        SCOPED_TRACE(stage);
        params.parallelism_config.pp_rank    = stage;
        params.parallelism_config.world_rank = stage;
        PPWarmupFactoryGuard factories;
        bool                 saw_warmup = false;
        PPExecutor::test_model_factory  = [&](const GptModelInitParams& init) {
            EXPECT_EQ(init.cache_manager, nullptr);
            EXPECT_FALSE(init.kv_cache_layer_layout.has_value());
            return std::make_unique<PPWarmupProbeModel>(stage, [&](const GptModelInputs& input) {
                saw_warmup = true;
                EXPECT_TRUE(input.warmup);
                EXPECT_TRUE(input.kv_cache_group_tags.empty());
                EXPECT_FALSE(input.kv_cache_block_id.defined());
                EXPECT_FALSE(input.kv_cache_kernel_block_id.defined());
                EXPECT_EQ(input.sequence_lengths.numel(), 0);
                EXPECT_TRUE(input.input_lengths.eq(19).all().item<bool>());
            });
        };
        EXPECT_THROW((void)std::make_unique<NormalEngine>(params, nullptr), PPWarmupObserved);
        EXPECT_TRUE(saw_warmup);
        runtimeSyncAndCheck();
    }
}

TEST_F(NormalEngineTest, testPpChunkedPrefillWarmupUsesStageCacheAndChunkShapes) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    autil::EnvGuard device_input("RTP_LLM_DEVICE_INPUT", "0");
    struct WarmupCase {
        int                       budget;
        SpeculativeType           type;
        RoleType                  role;
        std::vector<ForwardShape> shapes;
    };
    // Row-heavy shapes share the global chunk budget across all three rows.
    const WarmupCase cases[] = {
        {4, SP_TYPE_NONE, RoleType::PDFUSION,
         {{4, 0, 1}, {4, 4, 1}, {4, 8, 1}, {4, 12, 1}, {3, 16, 1}, {3, 18, 3}, {7, 0, 1}}},
        {5, SP_TYPE_MTP, RoleType::PDFUSION,
         {{4, 0, 1}, {4, 4, 1}, {4, 8, 1}, {4, 12, 1}, {3, 16, 1}, {3, 18, 3}, {7, 0, 1}}},
        {5, SP_TYPE_MTP, RoleType::PREFILL,
         {{4, 0, 1}, {4, 4, 1}, {4, 8, 1}, {4, 12, 1}, {3, 16, 1}, {3, 18, 3}, {7, 0, 1}}},
        {std::numeric_limits<int>::max(), SP_TYPE_NONE, RoleType::PREFILL,
         {{19, 0, 1}, {57, 0, 3}, {7, 0, 1}}},
    };
    const std::vector<std::string> expected_tags{"first", "last"};
    for (const auto& test_case : cases) {
        CustomConfig config;
        config.warm_up                  = true;
        config.prefill_chunk_size       = test_case.budget;
        config.max_context_batch_size   = 3;
        config.role_type                = test_case.role;
        config.multi_task_prompt_tokens = {{"system", {1, 2, 3, 4, 5, 6, 7}}};
        ModelConfig   model_config;
        RuntimeConfig runtime_config;
        KVCacheConfig kv_cache_config;
        auto params = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
        params.parallelism_config.pp_size               = 2;
        params.parallelism_config.world_size            = 2;
        params.parallelism_config.pp_stage_layer_counts = {1, 1};
        params.parallelism_config.role_type             = test_case.role;
        params.sp_config.type                           = test_case.type;
        params.sp_config.gen_num_per_cycle              = 3;
        params.model_config_.max_seq_len = 19 + std::max(1, NormalEngine::calculateReserveStep(params));
        params.model_config_.kv_cache_spec_descs = {
            {{"first", KVCacheSpecType::MultiHeadAttention}},
            {{"last", KVCacheSpecType::MultiHeadAttention}},
        };
        for (int stage : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "budget=" << test_case.budget << ", type=" << test_case.type
                                            << ", role=" << test_case.role << ", stage=" << stage);
            params.parallelism_config.pp_rank    = stage;
            params.parallelism_config.world_rank = stage;
            auto proposal = stage == 1 && test_case.type != SP_TYPE_NONE ? makeLocalProposalParams(params) : nullptr;
            PPWarmupFactoryGuard      factories;
            std::vector<ForwardShape> shapes;
            PPExecutor::test_model_factory = [&](const GptModelInitParams& init) {
                EXPECT_NE(init.cache_manager, nullptr);
                EXPECT_TRUE(init.kv_cache_layer_layout.has_value());
                if (init.cache_manager) {
                    const auto& cache = init.cache_manager->cacheConfig();
                    EXPECT_EQ(cache.layer_num, 1u);
                    EXPECT_EQ(cache.global_layer_begin, static_cast<uint32_t>(stage));
                    EXPECT_EQ(cache.groupTags(), expected_tags);
                    EXPECT_EQ(cache.layerIdsForGroup(expected_tags[stage]), std::vector<int>{0});
                    EXPECT_TRUE(cache.layerIdsForGroup(expected_tags[1 - stage]).empty());
                    EXPECT_EQ(cache.group(expected_tags[stage]).block_num, 2u);
                }
                // Stop on the final system-prompt shape, after the real chunk loop and row-heavy shape.
                return std::make_unique<PPWarmupProbeModel>(
                    stage,
                    [&](const GptModelInputs& input) {
                        shapes.push_back({input.combo_tokens.numel(),
                                          input.prefix_lengths.data_ptr<int32_t>()[0],
                                          input.input_lengths.numel()});
                        EXPECT_TRUE(input.warmup);
                        EXPECT_TRUE(input.is_fake_stream);
                        EXPECT_EQ(input.sequence_lengths.numel(), 0);
                        EXPECT_EQ(input.kv_cache_group_tags, expected_tags);
                        EXPECT_TRUE(input.kv_cache_block_id.eq(0).all().item<bool>());
                        EXPECT_TRUE(input.kv_cache_kernel_block_id.eq(0).all().item<bool>());
                    },
                    test_case.shapes.size());
            };
            EXPECT_THROW((void)std::make_unique<NormalEngine>(params, std::move(proposal)), PPWarmupObserved);
            EXPECT_EQ(shapes, test_case.shapes);
            runtimeSyncAndCheck();
        }
    }
}

TEST_F(NormalEngineTest, testPpDecodeWarmupUsesStageCacheAndSpeculativeHeadroom) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    autil::EnvGuard device_input("RTP_LLM_DEVICE_INPUT", "0");
    ModelConfig     model_config;
    RuntimeConfig   runtime_config;
    KVCacheConfig   kv_cache_config;
    auto            params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.runtime_config.warm_up                 = true;
    params.runtime_config.max_generate_batch_size = 2;
    params.model_config_.max_seq_len              = 64;
    params.model_config_.kv_cache_spec_descs      = {
        {{"first", KVCacheSpecType::MultiHeadAttention}},
        {{"last", KVCacheSpecType::MultiHeadAttention}},
    };
    params.parallelism_config.pp_size               = 2;
    params.parallelism_config.world_size            = 2;
    params.parallelism_config.pp_stage_layer_counts = {1, 1};
    params.parallelism_config.role_type             = RoleType::DECODE;
    params.pd_sep_config.role_type                  = RoleType::DECODE;
    params.sp_config.gen_num_per_cycle              = 3;
    params.sp_config.sp_dspark_mask_token_id        = 99;

    const std::vector<std::string> expected_tags{"first", "last"};
    for (auto type : {SP_TYPE_NONE, SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        for (int stage : {0, 1}) {
            SCOPED_TRACE(::testing::Message() << "type=" << type << ", stage=" << stage);
            params.sp_config.type                = type;
            params.parallelism_config.pp_rank    = stage;
            params.parallelism_config.world_rank = stage;
            const int warmup_length              = type == SP_TYPE_NONE ? 63 : type == SP_TYPE_DSPARK ? 55 : 57;
            std::unique_ptr<ProposeModelEngineInitParams> proposal;
            if (stage == 1 && type != SP_TYPE_NONE) {
                auto modules = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
                modules->push_back(std::make_unique<EngineInitParams>(params));
                proposal = std::make_unique<ProposeModelEngineInitParams>(type, 3, std::move(modules));
            }

            PPWarmupFactoryGuard factories;
            bool                 saw_warmup = false;
            PPExecutor::test_model_factory  = [&](const GptModelInitParams& init) {
                EXPECT_NE(init.cache_manager, nullptr);
                EXPECT_TRUE(init.kv_cache_layer_layout.has_value());
                if (init.cache_manager) {
                    const auto& cache = init.cache_manager->cacheConfig();
                    EXPECT_EQ(cache.layer_num, 1u);
                    EXPECT_EQ(cache.global_layer_begin, static_cast<uint32_t>(stage));
                    EXPECT_EQ(cache.groupTags(), expected_tags);
                    EXPECT_EQ(cache.layerIdsForGroup(expected_tags[stage]), std::vector<int>{0});
                    EXPECT_TRUE(cache.layerIdsForGroup(expected_tags[1 - stage]).empty());
                    EXPECT_EQ(cache.group(expected_tags[stage]).block_num, 2u);
                }
                return std::make_unique<PPWarmupProbeModel>(stage, [&](const GptModelInputs& input) {
                    saw_warmup = true;
                    EXPECT_TRUE(input.warmup);
                    EXPECT_EQ(input.kv_cache_group_tags, expected_tags);
                    ASSERT_GT(input.sequence_lengths.numel(), 0);
                    EXPECT_TRUE(input.input_lengths.eq(warmup_length).all().item<bool>());
                    EXPECT_TRUE(input.sequence_lengths.eq(warmup_length - 1).all().item<bool>());
                    ASSERT_TRUE(input.kv_cache_block_id.defined());
                    ASSERT_TRUE(input.kv_cache_kernel_block_id.defined());
                    EXPECT_EQ(input.kv_cache_block_id.sizes().vec(),
                              (std::vector<int64_t>{static_cast<int64_t>(expected_tags.size()),
                                                    input.input_lengths.numel(),
                                                    32}));
                    EXPECT_EQ(input.kv_cache_kernel_block_id.sizes().vec(), input.kv_cache_block_id.sizes().vec());
                    EXPECT_TRUE(input.kv_cache_block_id.eq(0).all().item<bool>());
                    EXPECT_TRUE(input.kv_cache_kernel_block_id.eq(0).all().item<bool>());
                });
            };
            EXPECT_THROW((void)std::make_unique<NormalEngine>(params, std::move(proposal)), PPWarmupObserved);
            EXPECT_TRUE(saw_warmup);
            runtimeSyncAndCheck();
        }
    }
}
#endif

TEST_F(NormalEngineTest, testFp8KVCache) {
    CustomConfig config;
    config.kv_cache_data_type = DataType::TYPE_FP8_E4M3;
    auto engine               = createMockEngine(config);

    std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
    query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
    query->generate_config                 = make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens = 5;
    query->generate_config->is_streaming   = false;

    shared_ptr<GenerateStream> stream = engine->enqueue(query);

    ASSERT_TRUE(stream != nullptr);
    auto output = stream->nextOutput();
    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs[0].aux_info.output_len, 5);
    ASSERT_EQ(output.value().generate_outputs[0].aux_info.input_len, 7);
    ASSERT_EQ(output.value().generate_outputs[0].aux_info.iter_count, 5);

    ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
    auto output2 = stream->nextOutput();
    ASSERT_TRUE(!output2.ok());
}

TEST_F(NormalEngineTest, testPrefillOnlyReturnsOneEmptyOutput) {
    CustomConfig config;
    auto         engine = createMockEngine(config);

    auto query                             = make_shared<GenerateInput>();
    query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    query->generate_config                 = make_shared<GenerateConfig>();
    query->generate_config->max_new_tokens = 0;

    auto       stream       = engine->enqueue(query);
    const auto input_length = stream->seqLength();
    auto       output       = stream->nextOutput();

    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs.size(), 1);
    EXPECT_TRUE(output.value().generate_outputs[0].finished);
    EXPECT_EQ(output.value().generate_outputs[0].output_ids.sizes(), (torch::IntArrayRef{1, 0}));
    EXPECT_EQ(stream->seqLength(), input_length);
    EXPECT_EQ(stream->outputTokenLen(), 0);
    EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
}

TEST_F(NormalEngineTest, testPrefillTimelineFromActualForward) {
    namespace memory_exporter = opentelemetry::exporter::memory;
    telemetry::TelemetryRuntime::shutdown(5000);
    std::shared_ptr<memory_exporter::InMemorySpanData> span_data;
    auto                       exporter = memory_exporter::InMemorySpanExporterFactory::Create(span_data);
    telemetry::TelemetryConfig trace_config;
    trace_config.enabled = true;
    trace_config.role    = "prefill";
    ASSERT_TRUE(telemetry::TelemetryRuntime::initWithExporter(std::move(exporter), trace_config));

    GenerateStream::TimeInfo times;
    bool                     request_ok = false;
    {
        CustomConfig config;
        config.role_type                       = RoleType::PREFILL;
        auto engine                            = createMockEngine(config);
        auto query                             = std::make_shared<GenerateInput>();
        query->begin_time_us                   = autil::TimeUtility::currentTimeInMicroSeconds();
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = std::make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 0;
        auto stream                            = engine->enqueue(query);
        auto output                            = stream->nextOutput();
        request_ok =
            output.ok() && output.value().generate_outputs.size() == 1 && output.value().generate_outputs[0].finished;
        const auto first_times = stream->getTimeInfo();
        ASSERT_EQ(first_times.prefill_previous_release_us, 0);
        stream->recordPrefillPreviousReleaseTime(first_times.prefill_forward_time_us + 1);
        times = stream->getTimeInfo();
        EXPECT_EQ(times.prefill_previous_release_us, 0);
    }

    EXPECT_TRUE(request_ok);
    EXPECT_GT(times.begin_time_us, 0);
    EXPECT_TRUE(times.running_started);
    EXPECT_GE(times.scheduler_enqueue_time_us, times.begin_time_us);
    EXPECT_LE(times.scheduler_enqueue_time_us, times.can_run_time_us);
    EXPECT_LE(times.can_run_time_us, times.kv_ready_time_us);
    EXPECT_LE(times.kv_ready_time_us, times.prefill_dispatch_time_us);
    EXPECT_LE(times.prefill_dispatch_time_us, times.prefill_forward_time_us);
    EXPECT_GT(times.prefill_forward_time_us, 0);
    EXPECT_LE(times.prefill_previous_release_us, times.prefill_dispatch_time_us);

    auto                   parent = telemetry::TelemetryRuntime::tracer()->StartSpan("prefill_actual_forward");
    telemetry::PhaseTiming timing;
    timing.begin_time_us               = times.begin_time_us;
    timing.running_started             = times.running_started;
    timing.running_started_time_us     = times.running_started_time_us;
    timing.generation_done             = times.generation_done;
    timing.generation_done_time_us     = times.generation_done_time_us;
    timing.synthesis_end_time_us       = autil::TimeUtility::currentTimeInMicroSeconds();
    timing.scheduler_enqueue_time_us   = times.scheduler_enqueue_time_us;
    timing.can_run_time_us             = times.can_run_time_us;
    timing.kv_ready_time_us            = times.kv_ready_time_us;
    timing.prefill_previous_release_us = times.prefill_previous_release_us;
    timing.prefill_dispatch_time_us    = times.prefill_dispatch_time_us;
    timing.prefill_forward_time_us     = times.prefill_forward_time_us;
    EXPECT_LE(times.prefill_forward_time_us, timing.synthesis_end_time_us);
    EXPECT_TRUE(telemetry::TelemetryRuntime::isActive());
    telemetry::synthesizePhaseSpans(parent, timing, telemetry::PhaseRole::Prefill, request_ok);
    parent->End();
    EXPECT_TRUE(telemetry::TelemetryRuntime::shutdown(5000));

    const auto                                 spans           = span_data->GetSpans();
    const opentelemetry::sdk::trace::SpanData* exported_parent = nullptr;
    for (const auto& span : spans) {
        if (span->GetName() == "prefill_actual_forward") {
            exported_parent = span.get();
        }
    }
    ASSERT_NE(exported_parent, nullptr);
    const auto& attrs = exported_parent->GetAttributes();
    const auto  value = [&](const char* key) {
        auto it = attrs.find(key);
        return it == attrs.end() ? int64_t{-1} : opentelemetry::nostd::get<int64_t>(it->second);
    };
    const int64_t admission = value(telemetry::kAttrRtpLlmPrefillAdmissionQueueWaitUs);
    const int64_t acquire   = value(telemetry::kAttrRtpLlmPrefillKvCacheAcquireWallUs);
    const int64_t early     = value(telemetry::kAttrRtpLlmPrefillEarlyBatchPrepareWallUs);
    const int64_t previous  = value(telemetry::kAttrRtpLlmPrefillPreviousBatchWaitUs);
    const int64_t final     = value(telemetry::kAttrRtpLlmPrefillFinalPrepareWallUs);
    EXPECT_GE(admission, 0);
    EXPECT_GE(acquire, 0);
    EXPECT_EQ(early, 0);
    EXPECT_GE(previous, 0);
    EXPECT_GE(final, 0);
    EXPECT_EQ(admission + acquire + early + previous + final,
              times.prefill_forward_time_us - times.scheduler_enqueue_time_us);
}

TEST_F(NormalEngineTest, testPipelineParallelismRejectsCompactLogprobsBeforeScheduling) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    engine->parallelism_config.pp_size = 2;
    auto query                              = make_shared<GenerateInput>();
    query->input_ids                        = torch::tensor({1, 2}, torch::kInt32);
    query->generate_config                  = make_shared<GenerateConfig>();
    query->generate_config->return_logprobs = true;

    auto stream = engine->makeStream(query);
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
    query->generate_config->return_logprobs  = false;
    query->generate_config->return_all_probs = ReturnAllProbsMode::DEFAULT;
    EXPECT_FALSE(engine->makeStream(query)->hasError());
}

TEST_F(NormalEngineTest, testDecodeRoleRejectsPrefillOnlyBeforeScheduling) {
    CustomConfig config;
    config.role_type = RoleType::DECODE;
    auto engine      = createMockEngine(config);

    auto zero_query                             = make_shared<GenerateInput>();
    zero_query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    zero_query->generate_config                 = make_shared<GenerateConfig>();
    zero_query->generate_config->max_new_tokens = 0;

    auto zero_stream = engine->enqueue(zero_query);
    ASSERT_NE(zero_stream, nullptr);
    EXPECT_TRUE(zero_stream->hasError());
    EXPECT_EQ(zero_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(zero_stream->curBlocksNum(), 0);
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);

    auto positive_query                             = make_shared<GenerateInput>();
    positive_query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
    positive_query->generate_config                 = make_shared<GenerateConfig>();
    positive_query->generate_config->max_new_tokens = 1;

    auto positive_stream = engine->makeStream(positive_query);
    ASSERT_NE(positive_stream, nullptr);
    EXPECT_FALSE(positive_stream->hasError());
    EXPECT_EQ(positive_stream->curBlocksNum(), 0);
}

TEST_F(NormalEngineTest, testSpeculativeAdmissionRejectsMultiSequenceEvenWhenDraftIsDisabled) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());

    auto make_query = [](int mode, bool disabled) {
        auto query                                   = make_shared<GenerateInput>();
        query->input_ids                             = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                       = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens       = 1;
        query->generate_config->force_disable_sp_run = disabled;
        query->generate_config->return_all_probs     = ReturnAllProbsMode::ORIGINAL;
        query->generate_config->num_return_sequences = mode == 0 ? 2 : 1;
        query->generate_config->num_beams            = mode == 1 ? 2 : 1;
        query->generate_config->variable_num_beams   = mode == 2 ? std::vector<int>{1, 2} : std::vector<int>{};
        return query;
    };
    for (auto type : {SP_TYPE_MTP, SP_TYPE_EAGLE, SP_TYPE_DSPARK}) {
        engine->sp_config.type = type;
        for (int mode = 0; mode < 3; ++mode) {
            for (bool disabled : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "type=" << type << ", mode=" << mode << ", disabled=" << disabled);
                auto query  = make_query(mode, disabled);
                auto stream = engine->makeStream(query);
                EXPECT_TRUE(stream->hasError());
                EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
                EXPECT_EQ(stream->curBlocksNum(), 0);

                auto [accepted, streams] = engine->enqueueMultiple({query});
                EXPECT_EQ(accepted, std::vector<bool>{false});
                ASSERT_EQ(streams.size(), 1);
                EXPECT_EQ(streams[0]->statusInfo().code(), ErrorCode::INVALID_PARAMS);
                EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
                EXPECT_EQ(query->generate_config->force_disable_sp_run, disabled);
                EXPECT_EQ(query->generate_config->return_all_probs, ReturnAllProbsMode::ORIGINAL);
            }
        }
    }
    auto fake        = make_query(0, true);
    fake->fake_query = true;
    EXPECT_FALSE(engine->makeStream(fake)->hasError());

    auto single                                   = make_query(0, true);
    single->generate_config->num_return_sequences = 1;
    EXPECT_FALSE(engine->makeStream(single)->hasError());

    engine->parallelism_config.pp_size          = 2;
    engine->sp_config.type                      = SP_TYPE_EAGLE;
    auto pp_query                               = make_query(0, true);
    pp_query->generate_config->return_all_probs = ReturnAllProbsMode::NONE;
    EXPECT_FALSE(engine->makeStream(pp_query)->hasError());

    engine->parallelism_config.pp_size = 1;
    engine->sp_config.type             = SP_TYPE_NONE;
    EXPECT_FALSE(engine->makeStream(make_query(1, true))->hasError());
}

TEST_F(NormalEngineTest, testDirectEngineEntriesConvertPrefillValidationErrorsToStreamErrors) {
    CustomConfig config;
    auto         engine = createMockEngine(config);

    auto make_invalid_query = [] {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 0;
        query->generate_config->min_new_tokens = 1;
        return query;
    };

    std::shared_ptr<GenerateStream> stream;
    EXPECT_NO_THROW(stream = engine->enqueue(make_invalid_query()));
    ASSERT_NE(stream, nullptr);
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);

    auto make_stream_query = make_invalid_query();
    EXPECT_NO_THROW(stream = engine->makeStream(make_stream_query));
    ASSERT_NE(stream, nullptr);
    EXPECT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);

    std::vector<std::shared_ptr<GenerateInput>>                  inputs{make_invalid_query(), make_invalid_query()};
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>> result;
    EXPECT_NO_THROW(result = engine->enqueueMultiple(inputs));
    EXPECT_EQ(result.first, std::vector<bool>({false, false}));
    ASSERT_EQ(result.second.size(), 2);
    for (const auto& invalid_stream : result.second) {
        ASSERT_NE(invalid_stream, nullptr);
        EXPECT_TRUE(invalid_stream->hasError());
        EXPECT_EQ(invalid_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    }
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
}

TEST_F(NormalEngineTest, testEnqueueMultipleRejectsMixedModesBeforeRoleFiltering) {
    CustomConfig config;
    config.role_type = RoleType::DECODE;
    auto engine      = createMockEngine(config);

    auto make_query = [](int64_t request_id, int64_t group_id, int max_new_tokens) {
        auto query                             = make_shared<GenerateInput>();
        query->request_id                      = request_id;
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        query->group_id                        = group_id;
        query->group_size                      = 2;
        return query;
    };

    for (bool generation_first : {false, true}) {
        const int64_t group_id = 100 + generation_first;
        auto          prefill  = make_query(10 + generation_first, group_id, 0);
        auto          generate = make_query(20 + generation_first, group_id, 1);
        auto          inputs   = generation_first ? std::vector<std::shared_ptr<GenerateInput>>{generate, prefill} :
                                                    std::vector<std::shared_ptr<GenerateInput>>{prefill, generate};

        auto [enqueue_successes, streams] = engine->enqueueMultiple(inputs);

        EXPECT_EQ(enqueue_successes, std::vector<bool>({false, false}));
        ASSERT_EQ(streams.size(), 2);
        for (const auto& stream : streams) {
            EXPECT_TRUE(stream->hasError());
            EXPECT_FALSE(stream->hasEvent(StreamEvents::CanRun));
            EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(stream->stopReason(), kMixedForceBatchGroupError);
        }
        EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
    }
}

TEST_F(NormalEngineTest, testEnqueueMultipleIgnoresInvalidStreamForModeCheck) {
    CustomConfig config;
    auto         engine = createMockEngine(config);

    auto make_query = [](int max_new_tokens, int min_new_tokens) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        query->generate_config->min_new_tokens = min_new_tokens;
        return query;
    };

    auto [enqueue_successes, streams] = engine->enqueueMultiple({make_query(0, 1), make_query(1, 0)});

    ASSERT_EQ(streams.size(), 2);
    EXPECT_EQ(enqueue_successes, std::vector<bool>({false, true}));
    EXPECT_TRUE(streams[0]->hasError());
    EXPECT_EQ(streams[0]->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_FALSE(streams[1]->hasError());
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 1);
}

class NormalEngineCustomOutputTest: public NormalEngineTest {
protected:
    static void SetUpTestSuite() {
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        // Observed on the CI ut-sm8x lane: without these two lines the process
        // segfaults during "import torch" (deepest frame: hashlib.py
        // __get_openssl_constructor) or aborts at teardown with glibc heap
        // corruption (corrupted size vs. prev_size) after the tests pass.
        // The binary links 3rdparty/3fs's libcrypto.so.1.1 and the sandbox puts
        // nvidia pip repos on sys.path; blocking the _hashlib import (hashlib
        // falls back to builtin digests) and dropping those sys.path entries
        // before importing torch makes the suite run to a clean exit. Exact
        // in-library corruption mechanics were not traced further.
        py::exec(R"(
import os, sys
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
import torch)");
    }

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

    static std::shared_ptr<GenerateInput> makeQuery(int max_new_tokens, int first_token = 1) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({first_token, 2, 3, 4}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = max_new_tokens;
        return query;
    }

    // Keep torch and pybind interpreter state alive across all selector cases.
    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

TEST_F(NormalEngineCustomOutputTest, testCustomOutputSelectedOnceBeforeSystemPrefix) {
    CustomConfig config;
    config.multi_task_prompt_tokens = {{"1", {8, 9, 10}}};
    auto engine                     = createMockEngine(config);
    // Join the loop to inspect entry/scheduler state without executing the mock model's logits-only output.
    ASSERT_TRUE(engine->stop().ok());
    engine->reserve_step_           = 4;
    int calls                       = 0;
    engine->custom_output_selector_ = py::cpp_function([&](const torch::Tensor& ids, py::object mask) {
        ++calls;
        EXPECT_EQ(ids.numel(), 4);
        EXPECT_EQ(ids[0].item<int>(), 1);
        EXPECT_TRUE(mask.is_none());
        return 2;
    });
    py::gil_scoped_release release;
    auto                   make_query = [&] {
        auto query                      = makeQuery(2);
        query->generate_config->task_id = "1";
        return query;
    };

    auto stream = engine->makeStream(make_query());
    EXPECT_EQ(calls, 1);
    engine->enqueue(stream);
    EXPECT_EQ(calls, 1);
    auto single = engine->enqueue(make_query());
    EXPECT_EQ(calls, 2);
    auto [successes, batch] = engine->enqueueMultiple({make_query(), make_query()});
    EXPECT_EQ(successes, std::vector<bool>({true, true}));
    ASSERT_EQ(batch.size(), 2);
    EXPECT_EQ(calls, 4);
    for (const auto& selected : {stream, single, batch[0], batch[1]}) {
        ASSERT_FALSE(selected->hasError());
        EXPECT_EQ(selected->reserveStep(), 4u);
        EXPECT_EQ(selected->inputLength(), 7);
        EXPECT_EQ(selected->generateInput()->custom_output_token_position, 5);
        EXPECT_EQ(selected->generateInput()->input_ids[5].item<int>(), 3);
    }
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 4);

    auto fake        = make_query();
    fake->fake_query = true;
    EXPECT_FALSE(engine->makeStream(fake)->hasError());
    EXPECT_EQ(fake->custom_output_token_position, -1);
    EXPECT_EQ(calls, 4);
}

TEST_F(NormalEngineCustomOutputTest, testPrefillOnlySkipsCustomSelectorAndCompletes) {
    auto engine                     = createMockEngine(CustomConfig{});
    int  calls                      = 0;
    engine->custom_output_selector_ = py::cpp_function([&](const torch::Tensor& ids, py::object) {
        ++calls;
        if (ids[0].item<int>() != 7) {
            throw py::value_error("generation prompt requires scoring token");
        }
        return 0;
    });
    py::gil_scoped_release release;

    auto generation = engine->makeStream(makeQuery(1, 7));
    ASSERT_FALSE(generation->hasError());
    EXPECT_EQ(generation->generateInput()->custom_output_token_position, 0);
    auto rejected = engine->enqueue(makeQuery(1));
    ASSERT_TRUE(rejected->hasError());
    EXPECT_EQ(rejected->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
    EXPECT_EQ(calls, 2);

    auto expect_finished = [&](const GenerateStreamPtr& stream) {
        auto output = stream->nextOutput(5000);
        ASSERT_TRUE(output.ok()) << output.status().ToString();
        ASSERT_EQ(output.value().generate_outputs.size(), 1);
        const auto& result = output.value().generate_outputs[0];
        EXPECT_TRUE(result.finished);
        EXPECT_EQ(result.output_ids.sizes(), (torch::IntArrayRef{1, 0}));
        EXPECT_FALSE(result.custom_output.has_value());
        EXPECT_FALSE(stream->hasError());
        EXPECT_EQ(stream->generateInput()->custom_output_token_position, -1);
        EXPECT_EQ(stream->reserveStep(), 0u);
        EXPECT_EQ(stream->seqLength(), 4);
        EXPECT_EQ(stream->outputTokenLen(), 0);
        EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        EXPECT_FALSE(stream->nextOutput(100).ok());
    };
    expect_finished(engine->enqueue(makeQuery(0)));
    // Failed generation must be filtered before the mixed-mode check, without reordering results.
    const std::vector<std::shared_ptr<GenerateInput>> inputs{makeQuery(0), makeQuery(1), makeQuery(0)};
    auto [successes, batch] = engine->enqueueMultiple(inputs);
    EXPECT_EQ(successes, std::vector<bool>({true, false, true}));
    ASSERT_EQ(batch.size(), inputs.size());
    for (size_t i = 0; i < batch.size(); ++i) {
        EXPECT_EQ(batch[i]->generateInput(), inputs[i]);
        if (i == 1) {
            EXPECT_TRUE(batch[i]->hasError());
            EXPECT_EQ(batch[i]->statusInfo().code(), ErrorCode::INVALID_PARAMS);
            EXPECT_EQ(batch[i]->curBlocksNum(), 0);
        } else {
            expect_finished(batch[i]);
        }
    }
    auto invalid                             = makeQuery(0);
    invalid->generate_config->min_new_tokens = 1;
    auto invalid_stream                      = engine->enqueue(invalid);
    EXPECT_TRUE(invalid_stream->hasError());
    EXPECT_EQ(invalid_stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_EQ(calls, 3);
}

TEST_F(NormalEngineTest, testSimple) {
    CustomConfig config;
    auto         engine = createMockEngine(config);

    ASSERT_TRUE(engine->resourceContext().cache_manager);
    ASSERT_FALSE(engine->resourceContext().system_prompt);
    ASSERT_FALSE(engine->resourceContext().reuse_cache);

    // test streaming query
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 3;
        query->generate_config->is_streaming   = true;
        query->generate_config->gen_timeline   = true;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.iter_count, 1);

        auto output2 = stream->nextOutput();
        ASSERT_TRUE(output2.ok());
        ASSERT_EQ(output2.value().generate_outputs[0].aux_info.output_len, 2);
        ASSERT_EQ(output2.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output2.value().generate_outputs[0].aux_info.iter_count, 2);

        auto output3 = stream->nextOutput();
        ASSERT_TRUE(output3.ok());
        ASSERT_EQ(output3.value().generate_outputs[0].aux_info.output_len, 3);
        ASSERT_EQ(output3.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output3.value().generate_outputs[0].aux_info.iter_count, 3);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output4 = stream->nextOutput();
        ASSERT_TRUE(!output4.ok());
    }

    // test non-streaming query
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 5;
        query->generate_config->is_streaming   = false;

        shared_ptr<GenerateStream> stream = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output = stream->nextOutput();
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs[0].aux_info.output_len, 5);
        ASSERT_EQ(output.value().generate_outputs[0].aux_info.input_len, 7);
        ASSERT_EQ(output.value().generate_outputs[0].aux_info.iter_count, 5);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    startKmonServiceStatus(nullptr);
    setKmonServiceServing(true);
    struct StopFrontendTestMetrics {
        ~StopFrontendTestMetrics() {
            stopKmonServiceStatus();
        }
    } stop_frontend_test_metrics;

    // test non-streaming query with AuxInfo-only frontend metric progress
    {
        std::shared_ptr<GenerateInput> query              = make_shared<GenerateInput>();
        query->input_ids                                  = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                            = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens            = 5;
        query->generate_config->is_streaming              = false;
        query->generate_config->frontend_metric_streaming = true;

        shared_ptr<GenerateStream> stream = engine->enqueue(query);
        ASSERT_TRUE(stream != nullptr);

        GenerateOutputs final_output;
        int             previous_output_len     = 0;
        int64_t         previous_generate_count = 0;
        while (true) {
            auto output = stream->nextOutput();
            ASSERT_TRUE(output.ok());
            if (!output.value().frontend_metric_only) {
                final_output = std::move(output.value());
                break;
            }
            const auto& generated = output.value().generate_outputs[0];
            ASSERT_FALSE(generated.output_ids.defined());
            ASSERT_GE(generated.aux_info.step_output_len, 0);
            ASSERT_GE(generated.aux_info.output_len, previous_output_len);
            ASSERT_LE(generated.aux_info.output_len, 5);
            previous_output_len = generated.aux_info.output_len;
            if (output.value().frontend_generate_token_num.has_value()) {
                ASSERT_GE(output.value().frontend_generate_token_num.value(), previous_generate_count);
                previous_generate_count = output.value().frontend_generate_token_num.value();
                ASSERT_TRUE(output.value().frontend_generate_execute_time_us.has_value());
            }
        }

        ASSERT_FALSE(final_output.frontend_metric_only);
        const auto& generated = final_output.generate_outputs[0];
        ASSERT_TRUE(generated.output_ids.defined());
        ASSERT_EQ(generated.output_ids.numel(), 5);
        ASSERT_EQ(generated.aux_info.output_len, 5);
        ASSERT_TRUE(final_output.frontend_generate_token_num.has_value());
        ASSERT_EQ(final_output.frontend_generate_token_num.value(), 4);
        ASSERT_TRUE(final_output.frontend_context_token_num.has_value());
        ASSERT_EQ(final_output.frontend_context_token_num.value(), 7);
        ASSERT_TRUE(final_output.frontend_generate_execute_time_us.has_value());
        ASSERT_GT(final_output.frontend_generate_execute_time_us.value(), 0);

        auto exhausted = stream->nextOutput();
        ASSERT_FALSE(exhausted.ok());
    }

    // A one-token request has no later decode frame. Its terminal response must
    // therefore carry the prefill counters from the same engine step.
    {
        std::shared_ptr<GenerateInput> query              = make_shared<GenerateInput>();
        query->input_ids                                  = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                            = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens            = 1;
        query->generate_config->is_streaming              = false;
        query->generate_config->frontend_metric_streaming = true;

        shared_ptr<GenerateStream> stream = engine->enqueue(query);
        ASSERT_TRUE(stream != nullptr);

        auto final_output = stream->nextOutput();
        ASSERT_TRUE(final_output.ok());
        ASSERT_FALSE(final_output.value().frontend_metric_only);
        ASSERT_TRUE(final_output.value().frontend_context_token_num.has_value());
        ASSERT_EQ(final_output.value().frontend_context_token_num.value(), 7);
        ASSERT_TRUE(final_output.value().frontend_context_execute_time_us.has_value());
        ASSERT_GT(final_output.value().frontend_context_execute_time_us.value(), 0);

        auto exhausted = stream->nextOutput();
        ASSERT_FALSE(exhausted.ok());
    }
}

TEST_F(NormalEngineTest, testParallelDispatchMultipleRequests) {
    CustomConfig config;
    config.output_dispatcher_worker_count = 2;
    auto engine                           = createMockEngine(config);

    auto make_query = [](int input_token) {
        auto query                             = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({input_token}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 2;
        query->generate_config->is_streaming   = false;
        return query;
    };

    auto [enqueue_successes, streams] = engine->enqueueMultiple({make_query(1), make_query(2)});
    ASSERT_EQ(enqueue_successes, (std::vector<bool>{true, true}));
    ASSERT_EQ(streams.size(), 2u);
    for (auto& stream : streams) {
        ASSERT_NE(stream, nullptr);
        auto output = stream->nextOutput();
        ASSERT_TRUE(output.ok());
        ASSERT_EQ(output.value().generate_outputs.size(), 1u);
        EXPECT_EQ(output.value().generate_outputs[0].aux_info.input_len, 1);
        EXPECT_EQ(output.value().generate_outputs[0].aux_info.output_len, 2);
        EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
    }

    engine.reset();
}

TEST_F(NormalEngineTest, testChunkedPrefillWarmupStartup) {
    CustomConfig config;
    config.warm_up                  = true;
    config.prefill_chunk_size       = 4;
    config.forward_shapes           = std::make_shared<std::vector<ForwardShape>>();
    config.multi_task_prompt_tokens = {{"system", {1, 2, 3, 4, 5, 6, 7}}};
    auto engine                     = createMockEngine(config);

    // Token-heavy: one row walks the 19-token prompt in budget-4 chunks. Row-heavy: four rows
    // share the budget, each executing one token after a block-aligned 18-token synthetic prefix.
    // The 7-token whole-segment shape runs once during warmup and once for the system prompt.
    ASSERT_EQ(*config.forward_shapes,
              (std::vector<ForwardShape>{
                  {4, 0, 1},
                  {4, 4, 1},
                  {4, 8, 1},
                  {4, 12, 1},
                  {3, 16, 1},
                  {4, 18, 4},
                  {7, 0, 1},
                  {7, 0, 1}}));
    const auto& cache_config = engine->resourceContext().cache_manager->cacheConfig();
    ASSERT_EQ(cache_config.groups().size(), 1u);
    ASSERT_EQ(cache_config.groups().front().block_num, 100u);
}

TEST_F(NormalEngineTest, testChunkedPrefillWarmupCapsIntMaxBudgetByContextBatchSize) {
    CustomConfig config;
    config.warm_up                = true;
    config.prefill_chunk_size     = std::numeric_limits<int>::max();
    config.max_context_batch_size = 8;
    config.forward_shapes         = std::make_shared<std::vector<ForwardShape>>();
    (void)createMockEngine(config);

    // The budget exceeds the prompt length, so all eight rows execute the full 19-token prompt.
    ASSERT_EQ(*config.forward_shapes,
              (std::vector<ForwardShape>{
                  {19, 0, 1},
                  {19 * 8, 0, 8},
              }));
}

TEST_F(NormalEngineTest, testChunkedPrefillWarmupAlignsPrefixWithOddBudget) {
    CustomConfig config;
    config.warm_up            = true;
    config.prefill_chunk_size = 5;
    config.forward_shapes     = std::make_shared<std::vector<ForwardShape>>();
    (void)createMockEngine(config);

    // Middle chunks align to two-token blocks; five row-heavy rows share the budget after prefix 18.
    ASSERT_EQ(*config.forward_shapes,
              (std::vector<ForwardShape>{
                  {4, 0, 1},
                  {4, 4, 1},
                  {4, 8, 1},
                  {4, 12, 1},
                  {3, 16, 1},
                  {5, 18, 5},
              }));
}

TEST_F(NormalEngineTest, testChunkedPrefillGenerationGraphWarmupUsesChunkShapes) {
    CustomConfig config;
    config.warm_up                = true;
    config.prefill_chunk_size     = 4;
    config.max_context_batch_size = 8;

    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params                = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
    params.parallelism_config.role_type = RoleType::PDFUSION;
    params.hw_kernel_config.enable_cuda_graph                        = true;
    params.hw_kernel_config.generation_prefill_capture_token_buckets = {4, 8};

    auto forward_shapes                = std::make_shared<std::vector<ForwardShape>>();
    NormalExecutor::test_model_factory = [vocab = model_config.vocab_size, forward_shapes](const GptModelInitParams&) {
        return std::make_unique<MockModel>(vocab, forward_shapes);
    };
    struct FactoryResetGuard {
        ~FactoryResetGuard() {
            NormalExecutor::test_model_factory = nullptr;
        }
    } factory_reset_guard;

    auto engine = std::make_shared<NormalEngine>(params, nullptr);

    EXPECT_EQ(*forward_shapes,
              (std::vector<ForwardShape>{
                  {4, 0, 1},
                  {4, 4, 1},
                  {4, 8, 1},
                  {4, 12, 1},
                  {3, 16, 1},
                  {4, 18, 4},
              }));
}

TEST_F(NormalEngineTest, testChunkedPrefillLossWarmupUsesWholeSegment) {
    CustomConfig config;
    config.warm_up            = true;
    config.warm_up_with_loss  = true;
    config.prefill_chunk_size = 4;
    config.forward_shapes     = std::make_shared<std::vector<ForwardShape>>();
    (void)createMockEngine(config);

    ASSERT_EQ(*config.forward_shapes, (std::vector<ForwardShape>{{19 * 128, 0, 128}}));
}

TEST_F(NormalEngineTest, testPpReserveCoversTwoWindowsWithoutAddingToMainDSparkReserve) {
    EngineInitParams params;
    for (const auto type : {SP_TYPE_MTP, SP_TYPE_DSPARK}) {
        params.sp_config.type              = type;
        params.sp_config.gen_num_per_cycle = 3;
        params.parallelism_config.pp_size  = 1;
        params.pd_sep_config.role_type     = RoleType::PDFUSION;
        EXPECT_EQ(NormalEngine::calculateReserveStep(params), type == SP_TYPE_DSPARK ? 9 : 4);
        params.parallelism_config.pp_size = 2;
        EXPECT_EQ(NormalEngine::calculateReserveStep(params), type == SP_TYPE_DSPARK ? 9 : 7);
        params.pd_sep_config.role_type = RoleType::PREFILL;
        EXPECT_EQ(NormalEngine::calculateReserveStep(params), type == SP_TYPE_DSPARK ? 9 : 7);
    }
    params.sp_config.type = SP_TYPE_NONE;
    EXPECT_EQ(NormalEngine::calculateReserveStep(params), 0);
}

TEST_F(NormalEngineTest, testSystemPrompt) {
    CustomConfig config;
    vector<int>  prompt_1           = {1, 2, 3};
    vector<int>  prompt_2           = {4, 5, 6, 7, 8, 9};
    config.multi_task_prompt_tokens = {{"1", prompt_1}, {"2", prompt_2}};
    config.reuse_cache              = false;
    config.enable_device_cache      = false;
    auto engine                     = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().cache_manager);
    ASSERT_TRUE(engine->resourceContext().system_prompt);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);
    ASSERT_TRUE(engine->resourceContext().enable_device_cache);
    const auto block_tree_cache = engine->resourceContext().cache_manager->blockTreeCache();
    ASSERT_NE(block_tree_cache, nullptr);
    ASSERT_TRUE(block_tree_cache->config().enable_device_cache);

    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 2);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({10, 20, 30, 40, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({10, 20, 30, 40, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->task_id        = "2";
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 6);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 6);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testReuseCacheOption) {
    CustomConfig config;
    config.reuse_cache = true;
    auto engine        = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);

    config.reuse_cache = false;
    auto engine2       = createMockEngine(config);
    ASSERT_FALSE(engine2->resourceContext().reuse_cache);
}

TEST_F(NormalEngineTest, testReuseCache) {
    CustomConfig config;
    config.reuse_cache = true;
    auto engine        = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 4);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testQueryReuseCacheWhenSwitchIsOn) {
    CustomConfig config;
    config.reuse_cache = true;
    auto engine        = createMockEngine(config);
    ASSERT_TRUE(engine->resourceContext().reuse_cache);

    // First query with reuse_cache = true
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = true;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    // Second query with reuse_cache = false (should not reuse cache)
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = false;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len,
                  0);  // Should be 0 because reuse_cache = false
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    // Third query with reuse_cache = true (should reuse cache)
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = true;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len, 4);  // Should be 4 because reuse_cache = true
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testQueryReuseCacheWhenSwitchIsOff) {
    // Test with engine-level reuse_cache = false (master switch off)
    CustomConfig config;
    config.reuse_cache = false;
    auto engine        = createMockEngine(config);
    ASSERT_FALSE(engine->resourceContext().reuse_cache);

    // Query with reuse_cache = true, but should be ignored because engine-level is false
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 5, 6, 7}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = true;  // This should be ignored
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len,
                  0);  // Should be 0 because engine-level reuse_cache = false
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }

    // Query with reuse_cache = false, should also result in no cache reuse
    {
        std::shared_ptr<GenerateInput> query   = make_shared<GenerateInput>();
        query->input_ids                       = torch::tensor({1, 2, 3, 4, 50, 60, 70}, torch::kInt32);
        query->generate_config                 = make_shared<GenerateConfig>();
        query->generate_config->max_new_tokens = 1;
        query->generate_config->reuse_cache    = false;
        shared_ptr<GenerateStream> stream      = engine->enqueue(query);

        ASSERT_TRUE(stream != nullptr);
        auto output1 = stream->nextOutput();
        ASSERT_TRUE(output1.ok());
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.output_len, 1);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.prefix_len, 0);
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.reuse_len,
                  0);  // Should be 0 because engine-level reuse_cache = false
        ASSERT_EQ(output1.value().generate_outputs[0].aux_info.input_len, 7);

        ASSERT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        auto output2 = stream->nextOutput();
        ASSERT_TRUE(!output2.ok());
    }
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithPrefillCP) {
    CustomConfig config;
    config.output_vocab_ids   = {0, 2, 7};
    config.prefill_cp_enabled = true;
    EXPECT_THROW(createMockEngine(config), std::exception);
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithDeviceInput) {
    CustomConfig config;
    config.output_vocab_ids = {0, 2, 7};
    setenv("RTP_LLM_DEVICE_INPUT", "1", 1);
    EXPECT_THROW(createMockEngine(config), std::exception);
    unsetenv("RTP_LLM_DEVICE_INPUT");
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithSpeculative) {
    CustomConfig config;
    config.output_vocab_ids    = {0, 2, 7};
    config.speculative_enabled = true;
    EXPECT_THROW(createMockEngine(config), std::exception);
}

TEST_F(NormalEngineTest, testRejectOutputVocabWithWarmUpWithLoss) {
    CustomConfig config;
    config.output_vocab_ids  = {0, 2, 7};
    config.warm_up_with_loss = true;
    EXPECT_THROW(createMockEngine(config), std::exception);
}

TEST_F(NormalEngineTest, testRejectInvalidOutputVocabIds) {
    CustomConfig unsorted;
    unsorted.output_vocab_ids = {7, 2, 0};
    EXPECT_THROW(createMockEngine(unsorted), std::exception);

    CustomConfig duplicated;
    duplicated.output_vocab_ids = {0, 2, 2, 7};
    EXPECT_THROW(createMockEngine(duplicated), std::exception);

    CustomConfig out_of_range;
    out_of_range.output_vocab_ids = {0, 2, 100};  // vocab_size is 100
    EXPECT_THROW(createMockEngine(out_of_range), std::exception);
}

TEST_F(NormalEngineTest, testAllowsUnsupportedCombosWithoutOutputVocab) {
    CustomConfig config;
    config.speculative_enabled = true;
    config.prefill_cp_enabled  = true;
    config.warm_up_with_loss   = true;
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params  = createEngineInitParams(config, model_config, runtime_config, kv_cache_config);
    params.sp_config.type = SP_TYPE_MTP;
    auto         proposal = makeLocalProposalParams(params);
    NormalEngine engine(params, std::move(proposal));
    EXPECT_NE(dynamic_cast<MtpExecutor*>(engine.executor_.get()), nullptr);
}

TEST_F(NormalEngineTest, testSm120FusedMoeRejectsDpOverOneBeforeWarmup) {
    ModelConfig   model_config;
    RuntimeConfig runtime_config;
    KVCacheConfig kv_cache_config;
    auto          params = createEngineInitParams(CustomConfig{}, model_config, runtime_config, kv_cache_config);
    params.moe_config.moe_strategy       = "fp8_fp4_ep_gather_reduce";
    params.parallelism_config.dp_size    = 2;
    params.parallelism_config.ep_size    = 2;
    params.parallelism_config.world_size = 2;
    try {
        NormalEngine engine(params, nullptr);
        FAIL() << "fp8_fp4_ep_gather_reduce with DP>1 must fail initialization";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("fp8_fp4_ep_gather_reduce with DP>1"), std::string::npos)
            << error.what();
    }
}

namespace {

class UnsupportedMtpTestProcessor: public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }
    void                     updateMultiSeqStatus(const std::vector<int>&) override {}
    std::optional<ErrorInfo> updateStatus(const torch::Tensor&, int32_t) override {
        return std::nullopt;
    }
};

class StepRecordingExecutor: public Executor {
public:
    absl::Status process(const ScheduleOutput& output, int64_t) override {
        calls.push_back(output);
        return absl::OkStatus();
    }
    std::vector<ScheduleOutput> calls;
};

class ScriptedScheduler: public SchedulerBase {
public:
    explicit ScriptedScheduler(std::list<GenerateStreamPtr> next_batch): next_batch_(std::move(next_batch)) {}

    absl::Status enqueue(const GenerateStreamPtr&) override {
        return absl::OkStatus();
    }
    std::pair<std::vector<bool>, std::vector<GenerateStreamPtr>>
    enqueueGroup(const std::vector<GenerateStreamPtr>& streams) override {
        return {std::vector<bool>(streams.size(), true), streams};
    }
    absl::StatusOr<ScheduleOutput> schedule() override {
        ScheduleOutput out;
        out.streams = std::move(next_batch_);
        next_batch_.clear();
        return out;
    }
    absl::Status stop() override {
        return absl::OkStatus();
    }
    bool empty() override {
        return next_batch_.empty();
    }
    int64_t lastScheduleTime() override {
        return 0;
    }
    int64_t onflightStreams() override {
        return static_cast<int64_t>(next_batch_.size());
    }

private:
    std::list<GenerateStreamPtr> next_batch_;
};

struct MtpEngineTestGuard {
    NormalEngine*                                 engine;
    std::unique_ptr<ProposeModelEngineInitParams> saved_propose;
    SpeculativeExecutionConfig                    saved_sp;
    ParallelismConfig                             saved_parallelism;
    PDSepConfig                                   saved_pd_sep;
    RuntimeConfig                                 saved_runtime;
    ~MtpEngineTestGuard() {
        engine->executor_.reset();
        engine->sp_config          = saved_sp;
        engine->parallelism_config = saved_parallelism;
        engine->pd_sep_config      = saved_pd_sep;
        engine->runtime_config     = saved_runtime;
        engine->propose_params_    = std::move(saved_propose);
    }
};

std::unique_ptr<ProposeModelEngineInitParams> makeTestMtpProposalParams() {
    ModelConfig   draft_model_config;
    RuntimeConfig draft_runtime_config;
    KVCacheConfig draft_kv_cache_config;
    auto          draft_params =
        createEngineInitParams(CustomConfig{}, draft_model_config, draft_runtime_config, draft_kv_cache_config);
    auto mtp_params = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
    mtp_params->push_back(std::make_unique<EngineInitParams>(std::move(draft_params)));
    return std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, 2, std::move(mtp_params));
}

}  // namespace

TEST_F(NormalEngineTest, testMtpDpStepPadsFakePrefillAndDecodeAfterUnsupportedLogitsProcessorDrop) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    MtpEngineTestGuard guard{engine.get(),
                             std::move(engine->propose_params_),
                             engine->sp_config,
                             engine->parallelism_config,
                             engine->pd_sep_config,
                             engine->runtime_config};
    engine->propose_params_              = makeTestMtpProposalParams();
    engine->sp_config.type               = SP_TYPE_MTP;
    engine->sp_config.gen_num_per_cycle  = 2;
    engine->pd_sep_config.role_type      = RoleType::PDFUSION;
    engine->parallelism_config.role_type = RoleType::PDFUSION;
    engine->parallelism_config.dp_size   = 2;
    engine->parallelism_config.pp_size   = 1;
    engine->parallelism_config.tp_size   = 1;

    auto  executor    = std::make_unique<StepRecordingExecutor>();
    auto* recorded    = executor.get();
    engine->executor_ = std::move(executor);

    const size_t initial_free_blocks = engine->resource_context_.cache_manager->freeBlocksNum();

    // Verify Layer 1 enqueue/batchEnqueue fast-fail on unsupported logits processor.
    auto bad_input                             = make_shared<GenerateInput>();
    bad_input->request_id                      = 501;
    bad_input->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
    bad_input->generate_config                 = make_shared<GenerateConfig>();
    bad_input->generate_config->max_new_tokens = 4;
    auto bad_enqueue_stream                    = engine->createStream(bad_input);
    bad_enqueue_stream->sampling_state_.logits_processors.push_back(std::make_shared<UnsupportedMtpTestProcessor>());
    auto batch_out = engine->batchEnqueue({bad_enqueue_stream});
    ASSERT_EQ(batch_out.size(), 1u);
    EXPECT_TRUE(bad_enqueue_stream->hasError());
    EXPECT_TRUE(bad_enqueue_stream->isFinished());
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);

    // Verify Layer 2 pre-padding filter when an incompatible stream reaches scheduler.
    auto sched_input                             = make_shared<GenerateInput>();
    sched_input->request_id                      = 502;
    sched_input->input_ids                       = torch::tensor({1, 2, 3}, torch::kInt32);
    sched_input->generate_config                 = make_shared<GenerateConfig>();
    sched_input->generate_config->max_new_tokens = 4;
    auto sched_stream                            = engine->createStream(sched_input);
    sched_stream->setReserveStep(engine->reserve_step_);
    sched_stream->sampling_state_.logits_processors.push_back(std::make_shared<UnsupportedMtpTestProcessor>());
    ASSERT_TRUE(engine->scheduler_->enqueue(sched_stream).ok());

    ASSERT_TRUE(engine->step().ok());
    EXPECT_TRUE(sched_stream->hasError());
    ASSERT_EQ(recorded->calls.size(), 1u);
    const auto& scheduled    = recorded->calls[0].streams;
    size_t      fake_prefill = 0;
    size_t      fake_decode  = 0;
    for (const auto& s : scheduled) {
        EXPECT_TRUE(s->isFakeStream());
        if (MtpExecutor::isPrefillPhaseStream(s)) {
            ++fake_prefill;
        } else {
            ++fake_decode;
        }
    }
    EXPECT_EQ(fake_prefill, 1u);
    EXPECT_EQ(fake_decode, 1u);
    recorded->calls.clear();

    // Next step reaps the errored stream and releases its KV blocks.
    ASSERT_TRUE(engine->step().ok());
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
    EXPECT_EQ(engine->resource_context_.cache_manager->freeBlocksNum(), initial_free_blocks);
}

TEST_F(NormalEngineTest, testMtpDpStepPadsOnlyClearedPhaseOnMixedExecutionModes) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    MtpEngineTestGuard guard{engine.get(),
                             std::move(engine->propose_params_),
                             engine->sp_config,
                             engine->parallelism_config,
                             engine->pd_sep_config,
                             engine->runtime_config};
    engine->propose_params_              = makeTestMtpProposalParams();
    engine->sp_config.type               = SP_TYPE_MTP;
    engine->sp_config.gen_num_per_cycle  = 2;
    engine->pd_sep_config.role_type      = RoleType::PDFUSION;
    engine->parallelism_config.role_type = RoleType::PDFUSION;
    engine->parallelism_config.dp_size   = 2;
    engine->parallelism_config.pp_size   = 1;
    engine->parallelism_config.tp_size   = 1;

    auto  executor    = std::make_unique<StepRecordingExecutor>();
    auto* recorded    = executor.get();
    engine->executor_ = std::move(executor);

    auto make_stream = [&](int64_t id, int max_new_tokens, bool is_ctx) {
        auto inp                             = make_shared<GenerateInput>();
        inp->request_id                      = id;
        inp->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
        inp->generate_config                 = make_shared<GenerateConfig>();
        inp->generate_config->max_new_tokens = max_new_tokens;
        auto s                               = engine->makeStream(inp);
        s->setIsContextStream(is_ctx);
        EXPECT_FALSE(s->hasError());
        return s;
    };
    auto prefill_only = make_stream(601, 0, true);
    auto normal_ctx   = make_stream(602, 4, true);
    auto active_dec   = make_stream(603, 4, false);
    engine->scheduler_ =
        std::make_unique<ScriptedScheduler>(std::list<GenerateStreamPtr>{prefill_only, normal_ctx, active_dec});

    ASSERT_TRUE(engine->step().ok());
    EXPECT_TRUE(prefill_only->hasError());
    EXPECT_TRUE(normal_ctx->hasError());
    EXPECT_FALSE(active_dec->hasError());
    ASSERT_EQ(recorded->calls.size(), 1u);
    size_t real_decode  = 0;
    size_t fake_prefill = 0;
    size_t fake_decode  = 0;
    for (const auto& s : recorded->calls[0].streams) {
        if (s->isFakeStream()) {
            if (MtpExecutor::isPrefillPhaseStream(s)) {
                ++fake_prefill;
            } else {
                ++fake_decode;
            }
        } else {
            EXPECT_EQ(s.get(), active_dec.get());
            ++real_decode;
        }
    }
    EXPECT_EQ(real_decode, 1u);
    EXPECT_EQ(fake_prefill, 1u);
    EXPECT_EQ(fake_decode, 0u);
    recorded->calls.clear();
}

TEST_F(NormalEngineTest, testMtpSingleDpEmptyAfterFilterSkipsExecutor) {
    auto engine = createMockEngine(CustomConfig{});
    ASSERT_TRUE(engine->stop().ok());
    MtpEngineTestGuard guard{engine.get(),
                             std::move(engine->propose_params_),
                             engine->sp_config,
                             engine->parallelism_config,
                             engine->pd_sep_config,
                             engine->runtime_config};
    engine->propose_params_              = makeTestMtpProposalParams();
    engine->sp_config.type               = SP_TYPE_MTP;
    engine->sp_config.gen_num_per_cycle  = 2;
    engine->pd_sep_config.role_type      = RoleType::PDFUSION;
    engine->parallelism_config.role_type = RoleType::PDFUSION;
    engine->parallelism_config.dp_size   = 1;
    engine->parallelism_config.pp_size   = 1;
    engine->parallelism_config.tp_size   = 1;

    auto  executor    = std::make_unique<StepRecordingExecutor>();
    auto* recorded    = executor.get();
    engine->executor_ = std::move(executor);

    const size_t initial_free_blocks = engine->resource_context_.cache_manager->freeBlocksNum();

    auto inp                             = make_shared<GenerateInput>();
    inp->request_id                      = 701;
    inp->input_ids                       = torch::tensor({1, 2}, torch::kInt32);
    inp->generate_config                 = make_shared<GenerateConfig>();
    inp->generate_config->max_new_tokens = 4;
    auto stream                          = engine->createStream(inp);
    stream->setReserveStep(engine->reserve_step_);
    stream->sampling_state_.logits_processors.push_back(std::make_shared<UnsupportedMtpTestProcessor>());
    ASSERT_TRUE(engine->scheduler_->enqueue(stream).ok());

    ASSERT_TRUE(engine->step().ok());
    EXPECT_TRUE(stream->hasError());
    EXPECT_TRUE(recorded->calls.empty());

    ASSERT_TRUE(engine->step().ok());
    EXPECT_EQ(engine->getScheduler().onflightStreams(), 0);
    EXPECT_EQ(engine->resource_context_.cache_manager->freeBlocksNum(), initial_free_blocks);
}

}  // namespace rtp_llm
