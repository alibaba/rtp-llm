#include <cstdlib>
#include <chrono>
#include <cstring>
#include <memory>
#include <limits>
#include <stdexcept>
#include "torch/all.h"
#if USING_CUDA
#include "c10/cuda/CUDAGuard.h"
#include "c10/cuda/CUDAStream.h"
#endif
#include "gtest/gtest.h"
#include "autil/EnvUtil.h"

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"

#define private public
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#undef private
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/SampleInfos.h"
#include "rtp_llm/cpp/models/logits_processor/LogitsProcessorStates.h"
#include "rtp_llm/cpp/models/logits_processor/ThinkModeLogitsProcessor.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/LinearBlocksUtil.h"

using namespace std;

namespace rtp_llm {

TEST(EngramHistoryTest, VerifyAndRejectedCandidatesDoNotPolluteNextHistory) {
    auto anchor   = torch::tensor({{10, 9, 8, 7}, {20, 19, 18, 17}}, torch::kInt32);
    auto verify   = torch::tensor({{10, 11, 12}, {20, 21, 22}}, torch::kInt32);
    auto windows  = mtp::makeEngramVerifyWindows(anchor, verify);
    auto expected = torch::tensor(
        {{10, 9, 8, 7}, {11, 10, 9, 8}, {12, 11, 10, 9}, {20, 19, 18, 17}, {21, 20, 19, 18}, {22, 21, 20, 19}},
        torch::kInt32);
    EXPECT_TRUE(torch::equal(windows, expected));
    auto accepted = torch::tensor({{30, 31, 32}, {40, 41, 42}}, torch::kInt32);
    auto lengths  = torch::tensor({1, 3}, torch::kInt32);
    auto next     = MtpBatchStreamProcessor::advanceEngramTokenWindows(anchor, accepted, lengths);
    EXPECT_TRUE(torch::equal(next, torch::tensor({{30, 10, 9, 8}, {42, 41, 40, 20}}, torch::kInt32)));
}

template<typename T>
std::vector<T> toVec(const torch::Tensor& t) {
    auto c = t.is_cuda() ? t.cpu().contiguous() : t.contiguous();
    return std::vector<T>(c.data_ptr<T>(), c.data_ptr<T>() + c.numel());
}

void fillScoreTokenIdsWithMemcpy(torch::Tensor&                    token_ids,
                                 const std::vector<torch::Tensor>& complete_token_ids,
                                 const std::vector<int64_t>&       seq_lens,
                                 int64_t                           score_len) {
    int64_t    batch_idx  = 0;
    auto*      dst        = token_ids.data_ptr<int32_t>();
    const auto dst_stride = token_ids.size(1);
    for (size_t stream_idx = 0; stream_idx < complete_token_ids.size(); ++stream_idx) {
        auto* src     = complete_token_ids[stream_idx].data_ptr<int32_t>();
        auto  seq_len = seq_lens[stream_idx];
        for (int64_t i = 0; i < score_len; ++i) {
            std::memcpy(dst + batch_idx * dst_stride, src, seq_len * sizeof(int32_t));
            ++batch_idx;
        }
    }
}

void fillScoreTokenIdsWithTorchCopy(torch::Tensor&                    token_ids,
                                    const std::vector<torch::Tensor>& complete_token_ids,
                                    const std::vector<int64_t>&       seq_lens,
                                    int64_t                           score_len) {
    int64_t batch_idx = 0;
    for (size_t stream_idx = 0; stream_idx < complete_token_ids.size(); ++stream_idx) {
        auto seq_len = seq_lens[stream_idx];
        token_ids.narrow(0, batch_idx, score_len)
            .narrow(1, 0, seq_len)
            .copy_(complete_token_ids[stream_idx].narrow(1, 0, seq_len).expand({score_len, seq_len}));
        batch_idx += score_len;
    }
}

template<typename Func>
double benchmarkUs(Func&& func, int iterations) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        func();
    }
    auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(end - start).count() / iterations;
}

// The ROCm compiler wrapper does not preserve -fno-access-control. Keep
// fixture-only stream state access in a derived test class on both platforms.
class ProcessorTestGenerateStream: public NormalGenerateStream {
public:
    using NormalGenerateStream::NormalGenerateStream;
    using GenerateStream::generate_status_;
    using GenerateStream::sampling_state_;
};

class MtpBatchStreamProcessorTest: public DeviceTestBase {
public:
    static CacheConfig makeProcessorCacheConfig() {
        return test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                              /*block_num=*/2,
                                              /*tokens_per_block=*/1,
                                              rtp_llm::TYPE_FP16);
    }

    GenerateStreamPtr createContextStream(const ModelConfig&     model_config,
                                          const RuntimeConfig&   runtime_config,
                                          const ResourceContext& resource_context,
                                          const vector<int>&     input_ids,
                                          const int              block_id,
                                          const vector<int>&     begin_think_token_ids = {},
                                          const vector<int>&     end_think_token_ids   = {},
                                          const int              num_return_sequences  = 1) {
        std::shared_ptr<GenerateInput> query = make_shared<GenerateInput>();
        query->input_ids       = torch::tensor(std::vector<int32_t>(input_ids.begin(), input_ids.end()), torch::kInt32);
        query->generate_config = make_shared<GenerateConfig>();
        query->generate_config->begin_think_token_ids = begin_think_token_ids;
        query->generate_config->end_think_token_ids   = end_think_token_ids;
        if (!end_think_token_ids.empty()) {
            query->generate_config->in_think_mode       = true;
            query->generate_config->max_thinking_tokens = 1024;
        }
        query->generate_config->num_return_sequences  = num_return_sequences;
        auto stream =
            make_shared<ProcessorTestGenerateStream>(query, model_config, runtime_config, resource_context, nullptr);
        if (!end_think_token_ids.empty()) {
            // Main's factory routes think constraints through grammar, so this
            // suite attaches the spec-verify think processor directly.
            auto think_processor = ThinkModeLogitsProcessor::fromGenerateInput(query, 1);
            if (think_processor != nullptr) {
                stream->sampling_state_.logits_processors.push_back(think_processor);
            }
        }
        BatchKVCacheResource addr;
        // New (refactored) BatchKVCacheResource: [batch_id][group_id] -> block_indices
        addr.resetBatchSize(1);
        addr.initGroups(makeProcessorCacheConfig().topologyPtr());
        addr.setBatchBlocks(0, "default", {block_id});
        stream->setKVCache(addr);

        auto        sp_output_buffer = std::make_shared<SpeculativeExecutorStreamOutput>();
        vector<int> propose_tokens   = vector<int>(2, -1);
        sp_output_buffer->tokens     = torch::tensor(propose_tokens, torch::kInt32).reshape({1, 2});
        stream->setReturnAllProbs(ReturnAllProbsMode::DEFAULT);
        stream->setSPOutputBuffer(sp_output_buffer);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setNeedReleaseResource(false);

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

        auto last_hidden_states   = sp_output_buffer->hidden_states;
        auto last_hidden_states_h = last_hidden_states.is_cuda() ? last_hidden_states.cpu() : last_hidden_states;
        EXPECT_EQ(expect_last_hidden_states, toVec<float>(last_hidden_states_h));
    }
};

class TestableMtpBatchStreamProcessor: public MtpBatchStreamProcessor {
public:
    using MtpBatchStreamProcessor::MtpBatchStreamProcessor;
    using MtpBatchStreamProcessor::overlayMtpCacheSnapshots;
};

TEST_F(MtpBatchStreamProcessorTest, DISABLED_benchmarkScoreTokenIdsTorchCopyVsMemcpy) {
    constexpr int64_t stream_count = 64;
    constexpr int64_t score_len    = 4;
    constexpr int64_t max_seq_len  = 65536;
    constexpr int     iterations   = 20;

    auto src_storage = torch::empty({stream_count, max_seq_len}, torch::kInt32);
    src_storage.random_(0, 32000);

    std::vector<torch::Tensor> complete_token_ids;
    std::vector<int64_t>       seq_lens;
    complete_token_ids.reserve(stream_count);
    seq_lens.reserve(stream_count);
    for (int64_t i = 0; i < stream_count; ++i) {
        complete_token_ids.push_back(src_storage.narrow(0, i, 1));
        seq_lens.push_back(max_seq_len - (i % 8) * 128);
    }

    auto pinned_i32 = torch::TensorOptions(torch::kInt32).pinned_memory(true);
    auto dst_memcpy = torch::empty({stream_count * score_len, max_seq_len + score_len}, pinned_i32);
    auto dst_torch  = torch::empty({stream_count * score_len, max_seq_len + score_len}, pinned_i32);

    dst_memcpy.fill_(-1);
    dst_torch.fill_(-1);
    fillScoreTokenIdsWithMemcpy(dst_memcpy, complete_token_ids, seq_lens, score_len);
    fillScoreTokenIdsWithTorchCopy(dst_torch, complete_token_ids, seq_lens, score_len);
    ASSERT_TRUE(torch::equal(dst_memcpy, dst_torch));

    auto memcpy_us = benchmarkUs(
        [&]() { fillScoreTokenIdsWithMemcpy(dst_memcpy, complete_token_ids, seq_lens, score_len); }, iterations);
    auto torch_us = benchmarkUs(
        [&]() { fillScoreTokenIdsWithTorchCopy(dst_torch, complete_token_ids, seq_lens, score_len); }, iterations);

    std::cout << "[mtp-score-token-ids-copy] streams=" << stream_count << " score_len=" << score_len
              << " max_seq_len=" << max_seq_len << " iterations=" << iterations << " memcpy_us=" << memcpy_us
              << " torch_copy_us=" << torch_us << " speedup=" << (memcpy_us / torch_us) << std::endl;
}

TEST_F(MtpBatchStreamProcessorTest, testGatherSpecSamplerInputBuildsPositionSpecificHistories) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 3;
    sp_config.type              = SP_TYPE_DSPARK;

    ResourceContext resource_context;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {5}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {6, 7}, 2);
    stream1->setScoreLen(sp_config.gen_num_per_cycle + 1);
    stream2->setScoreLen(sp_config.gen_num_per_cycle + 1);
    stream1->generateConfig()->do_sample   = true;
    stream1->generateConfig()->top_k       = 0;
    stream1->generateConfig()->top_p       = 0.8f;
    stream1->generateConfig()->temperature = 0.0f;
    stream2->generateConfig()->do_sample   = true;
    stream2->generateConfig()->top_k       = 0;
    stream2->generateConfig()->top_p       = 0.7f;
    stream2->generateConfig()->temperature = 1.0f;

    auto stream_groups = StreamGroups({stream1, stream2});
    auto processor     = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    GptModelInputs  model_inputs;
    GptModelOutputs model_output;
    model_output.logits =
        torch::full({static_cast<int64_t>(stream_groups.size() * (sp_config.gen_num_per_cycle + 1)), 7},
                    1000.0f,
                    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    model_output.logits.narrow(1, 0, model_config.vocab_size).zero_();

    auto draft_token_ids       = torch::tensor({1, 2, 3, 3, 2, 1}, torch::kInt32).reshape({2, 3});
    auto sampler_inputs_status = processor.gatherSpecSamplerInput(stream_groups, model_output, {}, draft_token_ids);
    ASSERT_TRUE(sampler_inputs_status.ok());

    const auto& sampler_inputs = sampler_inputs_status.value();
    EXPECT_EQ((std::vector<int64_t>{8, 4}), sampler_inputs.logits.sizes().vec());
    EXPECT_EQ((std::vector<int64_t>{8, 4}), sampler_inputs.all_probs.sizes().vec());
    EXPECT_TRUE(sampler_inputs.logits.eq(0).all().item<bool>());

    auto  token_ids = sampler_inputs.token_ids.cpu();
    auto  stride    = token_ids.size(1);
    auto* data      = token_ids.data_ptr<int32_t>();

    for (int64_t row = 0; row < 4; ++row) {
        EXPECT_EQ(5, data[row * stride]);
        EXPECT_EQ(1, data[row * stride + 1]);
        EXPECT_EQ(2, data[row * stride + 2]);
        EXPECT_EQ(3, data[row * stride + 3]);
    }
    for (int64_t row = 4; row < 8; ++row) {
        EXPECT_EQ(6, data[row * stride]);
        EXPECT_EQ(7, data[row * stride + 1]);
        EXPECT_EQ(3, data[row * stride + 2]);
        EXPECT_EQ(2, data[row * stride + 3]);
        EXPECT_EQ(1, data[row * stride + 4]);
    }
    EXPECT_EQ((std::vector<int32_t>{1, 2, 3, 4, 2, 3, 4, 5}), toVec<int32_t>(sampler_inputs.sequence_lengths));
    EXPECT_EQ((std::vector<int32_t>{0, 0, 0, 0, 0, 0, 0, 0}), toVec<int32_t>(sampler_inputs.top_k));
    EXPECT_EQ((std::vector<float>{0.8f, 0.8f, 0.8f, 0.8f, 0.7f, 0.7f, 0.7f, 0.7f}), toVec<float>(sampler_inputs.top_p));
    EXPECT_EQ((std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f}),
              toVec<float>(sampler_inputs.temperature));
}

TEST_F(MtpBatchStreamProcessorTest, testSpecSamplerInputMasksThinkBoundaryTokens) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 16;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 2;

    ResourceContext resource_context;
    auto stream = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 1, {7}, {8, 9});
    stream->setScoreLen(sp_config.gen_num_per_cycle + 1);

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    StreamGroups stream_groups({stream});

    GptModelInputs  model_input;
    GptModelOutputs model_output;
    model_output.logits = torch::zeros({3, 16}, torch::kFloat32);

    // Since the spec-logits overlap (#1262), stateful processors (think,
    // grammar) are excluded from the inline score-batch states and applied
    // through the SpecLogitsVerifyRunner vocab mask instead. Build that mask
    // exactly the way MtpExecutor::buildSpecLogitsVerifyInline wires it.
    SpecLogitsVerifyRunner             runner;
    SpecLogitsVerifyRunner::LaunchTask task;
    task.total_streams = 1;
    task.propose_step  = static_cast<int>(sp_config.gen_num_per_cycle);
    task.vocab_size    = model_config.vocab_size;
    task.draft_tokens  = torch::tensor(std::vector<int32_t>{1, 2}, torch::kInt32).reshape({1, 2});
    for (const auto& processor_ptr : stream->getAllLogitsProcessorPtr()) {
        ASSERT_NE(processor_ptr, nullptr);
        ASSERT_EQ(processor_ptr->mtpCapability().mode, MtpProcessorMode::SPEC_VERIFY);
        task.active.push_back({processor_ptr, /*stream_idx=*/0});
    }
    ASSERT_EQ(1u, task.active.size());
    auto spec_result = runner.run(task);
    ASSERT_TRUE(spec_result.has_active_processor);

    auto sampler_inputs_status =
        processor.gatherSpecSamplerInput(stream_groups, model_output, spec_result, task.draft_tokens);
    ASSERT_TRUE(sampler_inputs_status.ok());
    auto sampler_inputs = sampler_inputs_status.value();

    // Constrained/think processors ride the SpecLogitsVerifyRunner packed
    // allow-mask, which the gather applies to the verify logits inline; the
    // MTP verify sampler still carries no logits-processor states (main #1006
    // design). In think mode with remaining budget, only the begin-think
    // token is blocked while the end-think sequence stays open.
    EXPECT_EQ(sampler_inputs.logits_processor_states_ptr, nullptr);
    const float neg_inf = -std::numeric_limits<float>::max();
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(neg_inf, sampler_inputs.logits[i][7].item<float>());
        EXPECT_EQ(0, sampler_inputs.logits[i][8].item<float>());
        EXPECT_EQ(0, sampler_inputs.logits[i][9].item<float>());
    }
}

TEST_F(MtpBatchStreamProcessorTest, testPrefillDispatch) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 4;

    ResourceContext resource_context;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {2}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    std::list<GenerateStreamPtr> streams;
    streams.emplace_back(stream1);
    streams.emplace_back(stream2);

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    StreamGroups stream_groups(streams);

    MergedOutput target_output;
    target_output.model_output.all_hidden_states =
        torch::tensor({0.1f, 0.2f, 1.1f, 1.2f, 1.3f, 1.4f}, torch::kFloat32).reshape({3, 2});
    target_output.sampler_output.token_ids = torch::tensor({2, -1, 1, 1, 2, 3}, torch::kInt32).reshape({2, 3});
    target_output.sampler_output.all_probs = torch::tensor({0.1f, 0.9f, 0.2f, 0.8f}, torch::kFloat32).reshape({2, 2});

    MergedOutput draft_output;
    draft_output.model_output.all_hidden_states =
        torch::tensor({0.3f, 0.4f, 1.5f, 1.6f, 1.7f, 1.8f}, torch::kFloat32).reshape({3, 2});
    draft_output.sampler_output.token_ids = torch::tensor({2L, 0L}, torch::kInt64).reshape({2, 1});
    draft_output.sampler_output.all_probs =
        torch::tensor({0.2f, 0.1f, 0.3f, 0.5f, 0.3f, 0.1f, 0.4f, 0.2f}, torch::kFloat32).reshape({2, 4});

    auto status = processor.dispatchPrefill(stream_groups, std::move(target_output), std::move(draft_output));
    EXPECT_TRUE(status.ok());

    checkOutput(stream1, {2, 1}, {1, 2}, {0.2, 0.1, 0.3, 0.5}, {0.3, 0.4});
    checkOutput(stream2, {1, 2, 3}, {3, 0}, {0.3, 0.1, 0.4, 0.2}, {1.7, 1.8});
}

TEST_F(MtpBatchStreamProcessorTest, testDispatchDecodeStream) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 4;

    ResourceContext resource_context;
    resource_context.cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                                        /*block_num=*/10,
                                                                        /*tokens_per_block=*/2,
                                                                        rtp_llm::TYPE_INT8,
                                                                        /*local_head_num_kv=*/128,
                                                                        /*size_per_head=*/256));

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {2, 1}, 2);

    auto stream_groups = StreamGroups({stream1, stream2});

    speculative::SpeculativeSamplerOutput spec_decode_output;
    spec_decode_output.accept_len_cpu    = torch::tensor({5, 1}, torch::kInt32);
    spec_decode_output.accept_tokens_cpu = torch::tensor({{2, 3, 1, 3, 2}, {2, 0, 0, 0, 0}}, torch::kInt32);
    spec_decode_output.accept_len        = spec_decode_output.accept_len_cpu.to(torch::kCUDA);
    spec_decode_output.accept_tokens     = spec_decode_output.accept_tokens_cpu.to(torch::kCUDA);

    MergedOutput draft_prefill_output;
    draft_prefill_output.model_output.all_hidden_states =
        torch::tensor({0.2f, 0.02f, 0.3f, 0.03f, 0.4f, 0.04f, 0.5f, 0.05f, 0.6f, 0.06f, 1.3f, 0.13f}, torch::kFloat32)
            .reshape({6, 2});
    draft_prefill_output.sampler_output.token_ids = torch::tensor({0L, 3L}, torch::kInt64).reshape({2, 1});
    draft_prefill_output.sampler_output.all_probs =
        torch::tensor({0.2f, 0.1f, 0.3f, 0.5f, 0.3f, 0.1f, 0.4f, 0.2f}, torch::kFloat32).reshape({2, 4});

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    auto status = processor.dispatchDecode(stream_groups, spec_decode_output, std::move(draft_prefill_output));
    EXPECT_TRUE(status.ok());

    checkOutput(stream1, {1, 2, 3, 1, 3, 2}, {2, 0}, {0.2, 0.1, 0.3, 0.5}, {0.6, 0.06});
    checkOutput(stream2, {2, 1, 2}, {2, 3}, {0.3, 0.1, 0.4, 0.2}, {1.3, 0.13});
    // Device-state real_seq_len publication moved to the executor layer
    // (MtpExecutor::publishSyncMtpDeviceState); dispatchDecode itself only
    // performs host bookkeeping now, so no device-state asserts here.
}

TEST_F(MtpBatchStreamProcessorTest, testDispatchDecodeFixedWidthHiddenRowsInCompactLayout) {
    ModelConfig                model_config;
    RuntimeConfig              runtime_config;
    SpeculativeExecutionConfig sp_config;
    PDSepConfig                pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;

    model_config.max_seq_len = 64;
    model_config.vocab_size  = 4;
    model_config.hidden_size = 2;
    sp_config.type           = SP_TYPE_MTP;
    sp_config.gen_num_per_cycle = 4;

    auto            cache_config = makeProcessorCacheConfig();
    auto            cache_manager = std::make_shared<KVCacheManager>(cache_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {2, 1}, 2);
    auto              stream_groups = StreamGroups({stream1, stream2});

    speculative::SpeculativeSamplerOutput spec_decode_output;
    spec_decode_output.accept_len_cpu    = torch::tensor({2, 1}, torch::kInt32);
    spec_decode_output.accept_tokens_cpu = torch::tensor({{3, 2, 0, 0, 0}, {1, 0, 0, 0, 0}}, torch::kInt32);
    spec_decode_output.accept_len        = spec_decode_output.accept_len_cpu.to(torch::kCUDA);
    spec_decode_output.accept_tokens     = spec_decode_output.accept_tokens_cpu.to(torch::kCUDA);

    // Fixed-width F6-A draft hidden rows: 2 streams * (4 + 1) rows = 10 rows.
    // Stream 0 last accepted token is row 0 + 2 - 1 = 1; stream 1 is row 5 + 1 - 1 = 5.
    MergedOutput draft_prefill_output;
    auto         hidden_rows = torch::zeros({10, 2}, torch::kFloat32);
    hidden_rows[1][0]        = 7.5f;
    hidden_rows[1][1]        = -0.5f;
    hidden_rows[5][0]        = 9.25f;
    hidden_rows[5][1]        = 1.25f;
    draft_prefill_output.model_output.all_hidden_states = hidden_rows;
    draft_prefill_output.sampler_output.token_ids       = torch::tensor({1L, 2L}, torch::kInt64).reshape({2, 1});
    draft_prefill_output.sampler_output.all_probs =
        torch::tensor({0.1f, 0.7f, 0.1f, 0.1f, 0.2f, 0.1f, 0.6f, 0.1f}, torch::kFloat32).reshape({2, 4});

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    ASSERT_EQ(processor.draftInputLayout(), mtp::DraftInputLayout::COMPACT);

    auto status = processor.dispatchDecode(
        stream_groups, spec_decode_output, std::move(draft_prefill_output), /*effective_propose_step=*/4,
        /*fixed_width_hidden_rows=*/true);
    EXPECT_TRUE(status.ok());

    checkOutput(stream1, {1, 3, 2}, {2, 1}, {0.1, 0.7, 0.1, 0.1}, {7.5, -0.5});
    checkOutput(stream2, {2, 1, 1}, {1, 2}, {0.2, 0.1, 0.6, 0.1}, {9.25, 1.25});
}

TEST_F(MtpBatchStreamProcessorTest, EmptyDSpARKDecodeRoundPreservesEmptyEngramHistory) {
    ModelConfig model_config;
    model_config.max_seq_len                         = 128;
    model_config.vocab_size                          = 8;
    model_config.num_layers                          = 1;
    model_config.attn_config.v41_kv_source_layer_ids = {0};
    SpeculativeExecutionConfig sp_config;
    sp_config.type              = SP_TYPE_DSPARK;
    sp_config.gen_num_per_cycle = 3;
    MtpBatchStreamProcessor processor(model_config, {}, {}, makeProcessorCacheConfig(), sp_config, false);
    TensorHolder            holder;
    StreamGroups            empty(std::list<GenerateStreamPtr>{});
    auto                    input = processor.gatherDecodeModelInput(empty, holder);
    ASSERT_TRUE(input.ok());
    EXPECT_EQ(input->combo_tokens.numel(), 0);
    ASSERT_TRUE(input->engram_token_windows.defined());
    EXPECT_EQ(input->engram_token_windows.sizes().vec(), (std::vector<int64_t>{0, 4}));
    auto round_state = processor.buildDSparkRoundState(empty, input.value(), holder);
    processor.prepareDSparkProposeModelInput(round_state, input.value(), holder);
    processor.prepareDSparkTargetVerifyModelInput(round_state, input.value(), {}, holder);
    EXPECT_EQ(input->combo_tokens.numel(), 0);
    EXPECT_EQ(input->engram_token_windows.sizes().vec(), (std::vector<int64_t>{0, 4}));
}

TEST_F(MtpBatchStreamProcessorTest, testGatherDecodeModelInput) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 4;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {2}, 2);

    stream1->getSPOutputBuffer()->hidden_states = torch::tensor({{0.1f, 0.2f}});
    stream2->getSPOutputBuffer()->hidden_states = torch::tensor({{1.1f, 1.2f}});

    auto stream_groups = StreamGroups({stream1, stream2});

    auto processor = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    auto         model_input = processor.gatherDecodeModelInput(stream_groups, holder);
    EXPECT_TRUE(model_input.ok());
    const std::vector<std::string> expected_tags = {cache_config.topology().groups().front().tag};
    EXPECT_EQ(model_input->kv_cache_group_tags, expected_tags);
    auto async_input = model_input.value();
    model_input->kv_cache_group_tags.clear();
    EXPECT_EQ(async_input.kv_cache_group_tags, expected_tags);
    EXPECT_TRUE(torch::equal(async_input.kv_cache_block_id, model_input->kv_cache_block_id));
    EXPECT_TRUE(torch::equal(async_input.kv_cache_kernel_block_id, model_input->kv_cache_kernel_block_id));

    auto          last_hidden_states        = model_input.value().last_hidden_states;
    auto          last_hidden_states_h      = last_hidden_states.cpu().clone();
    vector<float> expect_last_hidden_states = {0.1, 0.2, 1.1, 1.2};
    EXPECT_EQ(expect_last_hidden_states, toVec<float>(last_hidden_states_h));
}

TEST_F(MtpBatchStreamProcessorTest, testPrepareOneStepSpecDecodeModelInput) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 1;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    auto context_token_1 = torch::tensor({2}, torch::kInt32).reshape({1, 1});
    auto context_token_2 = torch::tensor({3}, torch::kInt32).reshape({1, 1});

    stream1->update({context_token_1,
                     1,
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor()});
    stream2->update({context_token_2,
                     1,
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor()});

    vector<int> propose_tokens_1 = {2, 3};
    vector<int> propose_tokens_2 = {3, 1};

    stream1->getSPOutputBuffer()->tokens = torch::tensor(propose_tokens_1, torch::kInt32).reshape({1, 2});
    stream2->getSPOutputBuffer()->tokens = torch::tensor(propose_tokens_2, torch::kInt32).reshape({1, 2});

    auto stream_groups = StreamGroups({stream1, stream2});

    auto processor = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    auto         model_input_status = processor.gatherDecodeModelInput(stream_groups, holder);
    EXPECT_TRUE(model_input_status.ok());

    auto& model_input            = model_input_status.value();
    model_input.sequence_lengths = torch::tensor({1, 2}, torch::kInt32);
    const auto payload_tags      = model_input.kv_cache_group_tags;
    const auto physical_table    = model_input.kv_cache_block_id;
    const auto kernel_table      = model_input.kv_cache_kernel_block_id;

    processor.prepareOneStepSpecDecodeModelInput(stream_groups, model_input, holder);
    EXPECT_EQ(model_input.kv_cache_group_tags, payload_tags);
    EXPECT_TRUE(torch::equal(model_input.kv_cache_block_id, physical_table));
    EXPECT_TRUE(torch::equal(model_input.kv_cache_kernel_block_id, kernel_table));

    auto        combo_tokens        = model_input.combo_tokens;
    vector<int> expect_combo_tokens = {2, 3, 3, 1};
    EXPECT_EQ(expect_combo_tokens, toVec<int>(combo_tokens));

    auto        prefix_lengths        = model_input.prefix_lengths;
    vector<int> expect_prefix_lengths = {1, 2};
    EXPECT_EQ(expect_prefix_lengths, toVec<int>(prefix_lengths));

    auto        input_lengths        = model_input.input_lengths;
    vector<int> expect_input_lengths = {2, 2};
    EXPECT_EQ(expect_input_lengths, toVec<int>(input_lengths));

    auto sequence_lengths = model_input.sequence_lengths;
    EXPECT_TRUE(sequence_lengths.is_cuda());
    EXPECT_EQ(0, sequence_lengths.size(0));

    auto        lm_output_indexes        = model_input.lm_output_indexes;
    vector<int> expect_lm_output_indexes = {0, 1, 2, 3};
    EXPECT_TRUE(lm_output_indexes.is_cuda());
    EXPECT_EQ(expect_lm_output_indexes, toVec<int>(lm_output_indexes));

    // Qwen4 target verification consumes two adjacent text positions per
    // stream. All three MRoPE components must advance together; otherwise the
    // sparse target and draft indexer disagree about the accepted row.
    auto position_ids = toVec<int>(model_input.combo_position_ids);
    ASSERT_EQ(position_ids.size(), 2 * 2 * 3);
    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t dim = 0; dim < 3; ++dim) {
            const size_t first  = (batch * 2) * 3 + dim;
            const size_t second = (batch * 2 + 1) * 3 + dim;
            EXPECT_EQ(position_ids[first], expect_prefix_lengths[batch]);
            EXPECT_EQ(position_ids[second], expect_prefix_lengths[batch] + 1);
            EXPECT_EQ(position_ids[second], position_ids[first] + 1);
        }
    }
}

TEST_F(MtpBatchStreamProcessorTest, testPrepareOneStepSpecDecodeModelInputFromDeviceState) {
    setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1", 1);
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 1;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    auto context_token_1 = torch::tensor({2}, torch::kInt32).reshape({1, 1});
    auto context_token_2 = torch::tensor({3}, torch::kInt32).reshape({1, 1});
    stream1->update({context_token_1,
                     1,
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor()});
    stream2->update({context_token_2,
                     1,
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor()});

    const auto                          cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GenerateStream::MtpAsyncDeviceState state1;
    state1.accept_len_gpu     = torch::tensor({2}, torch::kInt32).to(torch::kCUDA);
    state1.accept_tokens_gpu  = torch::tensor({{2, 3}}, torch::kInt32).to(torch::kCUDA);
    state1.next_seq_len_gpu   = torch::full({1}, 7, cuda_i32);
    state1.propose_tokens_gpu = torch::tensor({{1}}, torch::kInt32).to(torch::kCUDA);
    stream1->setMtpAsyncDeviceState(std::move(state1));

    GenerateStream::MtpAsyncDeviceState state2;
    state2.accept_len_gpu     = torch::tensor({1}, torch::kInt32).to(torch::kCUDA);
    state2.accept_tokens_gpu  = torch::tensor({{1, 0}}, torch::kInt32).to(torch::kCUDA);
    state2.next_seq_len_gpu   = torch::full({1}, 4, cuda_i32);
    state2.propose_tokens_gpu = torch::tensor({{2}}, torch::kInt32).to(torch::kCUDA);
    stream2->setMtpAsyncDeviceState(std::move(state2));

    auto stream_groups = StreamGroups({stream1, stream2});

    auto processor = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    auto         model_input_status = processor.gatherDecodeModelInput(stream_groups, holder);
    EXPECT_TRUE(model_input_status.ok());

    auto& model_input            = model_input_status.value();
    model_input.sequence_lengths = torch::tensor({99, 99}, torch::kInt32);

    processor.prepareOneStepSpecDecodeModelInput(stream_groups, model_input, holder);

    vector<int> expect_combo_tokens = {3, 1, 1, 2};
    EXPECT_TRUE(model_input.combo_tokens.is_cuda());
    EXPECT_EQ(expect_combo_tokens, toVec<int>(model_input.combo_tokens));

    vector<int> expect_prefix_lengths = {6, 3};
    EXPECT_TRUE(model_input.prefix_lengths.is_cuda());
    EXPECT_EQ(expect_prefix_lengths, toVec<int>(model_input.prefix_lengths));
    EXPECT_TRUE(model_input.sequence_lengths.is_cuda());
    EXPECT_EQ(0, model_input.sequence_lengths.size(0));

    vector<int> expect_input_lengths = {2, 2};
    EXPECT_TRUE(model_input.input_lengths.is_cuda());
    EXPECT_EQ(expect_input_lengths, toVec<int>(model_input.input_lengths));

    auto position_ids = toVec<int>(model_input.combo_position_ids);
    ASSERT_EQ(position_ids.size(), 2 * 2 * 3);
    EXPECT_TRUE(model_input.combo_position_ids.is_cuda());
    EXPECT_EQ(model_input.combo_position_ids.scalar_type(), torch::kInt32);
    EXPECT_TRUE(model_input.combo_position_ids.is_contiguous());
    for (size_t batch = 0; batch < 2; ++batch) {
        for (size_t dim = 0; dim < 3; ++dim) {
            const size_t first  = (batch * 2) * 3 + dim;
            const size_t second = (batch * 2 + 1) * 3 + dim;
            EXPECT_EQ(position_ids[first], expect_prefix_lengths[batch]);
            EXPECT_EQ(position_ids[second], expect_prefix_lengths[batch] + 1);
            EXPECT_EQ(position_ids[second], position_ids[first] + 1);
        }
    }
    unsetenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
}

TEST_F(MtpBatchStreamProcessorTest, testExpandTargetVerifyPositionIdsPreservesMropeOffsetFromDevicePrefix) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 3;

    ResourceContext resource_context;
    auto            stream = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3, 4}, 1);
    // The final multimodal row has max position 12. Relative to the canonical
    // input-length anchor 3, decode positions therefore carry offset 9.
    stream->setContextPositionIds(torch::tensor({0, 0, 0, 1, 1, 1, 7, 9, 8, 10, 12, 11}, torch::kInt32));

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    GptModelInputs model_input;
    model_input.combo_position_ids = torch::zeros({6}, torch::kInt32);
    auto authoritative_prefix      = torch::tensor({20, 40}, torch::kInt32).to(torch::kCUDA);

    processor.expandTargetVerifyPositionIds(StreamGroups({stream, stream}), model_input, authoritative_prefix);

    EXPECT_TRUE(model_input.combo_position_ids.is_cuda());
    EXPECT_EQ(model_input.combo_position_ids.scalar_type(), torch::kInt32);
    EXPECT_TRUE(model_input.combo_position_ids.is_contiguous());
    EXPECT_EQ(
        (vector<int>{29, 29, 29, 30, 30, 30, 31, 31, 31, 32, 32, 32, 49, 49, 49, 50, 50, 50, 51, 51, 51, 52, 52, 52}),
        toVec<int>(model_input.combo_position_ids));
}

TEST_F(MtpBatchStreamProcessorTest, testprepareDecodeDraftModelInput) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 2;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    auto context_token_1 = torch::tensor({2}, torch::kInt32).reshape({1, 1});
    auto context_token_2 = torch::tensor({3}, torch::kInt32).reshape({1, 1});

    stream1->update({context_token_1,
                     1,
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor()});
    stream2->update({context_token_2,
                     1,
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor(),
                     torch::Tensor()});

    vector<int> propose_tokens_1 = {2, 3};
    vector<int> propose_tokens_2 = {3, 1};

    stream1->getSPOutputBuffer()->tokens        = torch::tensor(propose_tokens_1, torch::kInt32).reshape({1, 2});
    stream2->getSPOutputBuffer()->tokens        = torch::tensor(propose_tokens_2, torch::kInt32).reshape({1, 2});
    stream1->getSPOutputBuffer()->hidden_states = torch::tensor({{0.1f, 0.2f}});
    stream2->getSPOutputBuffer()->hidden_states = torch::tensor({{1.1f, 1.2f}});

    auto stream_groups = StreamGroups({stream1, stream2});

    auto processor = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    auto         model_input_status = processor.gatherDecodeModelInput(stream_groups, holder);
    EXPECT_TRUE(model_input_status.ok());

    auto& model_input                = model_input_status.value();
    model_input.sequence_lengths     = torch::tensor({1, 2}, torch::kInt32);
    const auto original_position_ids = model_input.combo_position_ids.clone();

    processor.prepareDecodeDraftModelInput(stream_groups, model_input, holder);

    auto        combo_tokens        = model_input.combo_tokens;
    vector<int> expect_combo_tokens = {3, 1};
    EXPECT_EQ(expect_combo_tokens, toVec<int>(combo_tokens));

    auto        lm_output_indexes        = model_input.lm_output_indexes;
    vector<int> expect_lm_output_indexes = {0, 1};
    EXPECT_TRUE(lm_output_indexes.is_cuda());
    EXPECT_EQ(expect_lm_output_indexes, toVec<int>(lm_output_indexes));

    auto expect_positions =
        [](const GptModelInputs& input, const vector<int>& expected_prefix, const vector<int>& expected_sequence) {
            EXPECT_TRUE(input.prefix_lengths.is_cuda());
            EXPECT_TRUE(input.sequence_lengths.is_cuda());
            EXPECT_EQ(torch::kInt32, input.prefix_lengths.scalar_type());
            EXPECT_EQ(torch::kInt32, input.sequence_lengths.scalar_type());
            EXPECT_EQ(expected_prefix, toVec<int>(input.prefix_lengths));
            EXPECT_EQ(expected_sequence, toVec<int>(input.sequence_lengths));
            EXPECT_EQ(expected_sequence, toVec<int>(input.prefix_lengths));
        };
    expect_positions(model_input, {1, 2}, {1, 2});
    ASSERT_EQ(model_input.combo_position_ids.numel(), 2 * 3);
    EXPECT_TRUE(torch::equal(model_input.combo_position_ids, original_position_ids));

    // Legacy GPU propose-token path receives the normal decode position.
    stream1->getSPOutputBuffer()->propose_tokens_gpu = torch::tensor({{3}}, torch::kInt32).to(torch::kCUDA);
    stream2->getSPOutputBuffer()->propose_tokens_gpu = torch::tensor({{1}}, torch::kInt32).to(torch::kCUDA);
    model_input.sequence_lengths                     = torch::tensor({4, 5}, torch::kInt32);
    processor.prepareDecodeDraftModelInput(stream_groups, model_input, holder);

    expect_positions(model_input, {4, 5}, {4, 5});
    EXPECT_TRUE(torch::equal(model_input.combo_position_ids, original_position_ids));

    // Device state includes the carried target token. Draft KV and target
    // verification both start one slot before that committed length.
    GenerateStream::MtpAsyncDeviceState state1;
    state1.propose_tokens_gpu = torch::tensor({{3}}, torch::kInt32).to(torch::kCUDA);
    state1.next_seq_len_gpu   = torch::tensor({7}, torch::kInt32).to(torch::kCUDA);
    stream1->setMtpAsyncDeviceState(std::move(state1));

    GenerateStream::MtpAsyncDeviceState state2;
    state2.propose_tokens_gpu = torch::tensor({{1}}, torch::kInt32).to(torch::kCUDA);
    state2.next_seq_len_gpu   = torch::tensor({4}, torch::kInt32).to(torch::kCUDA);
    stream2->setMtpAsyncDeviceState(std::move(state2));

    model_input.sequence_lengths = torch::tensor({99, 99}, torch::kInt32);
    processor.prepareDecodeDraftModelInput(stream_groups, model_input, holder);

    expect_positions(model_input, {6, 3}, {6, 3});
    EXPECT_TRUE(torch::equal(model_input.combo_position_ids, original_position_ids));
}

TEST_F(MtpBatchStreamProcessorTest, DraftPreparationPreservesProposalOnlyRowsAndDeviceLengths) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    for (const auto* enabled : {"0", "1"}) {
        autil::EnvGuard device_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", enabled);
        SCOPED_TRACE(enabled);
        for (bool pending : {false, true}) {
            SCOPED_TRACE(pending);
            ModelConfig model_config;
            model_config.max_seq_len                           = 2048;
            model_config.vocab_size                            = 32;
            model_config.num_layers                            = 1;
            model_config.mm_model_config.mm_position_ids_style = MROPE;
            model_config.attn_config.rope_config.index_factor  = 3;
            SpeculativeExecutionConfig sp_config;
            sp_config.gen_num_per_cycle = 3;
            RuntimeConfig   runtime_config;
            ResourceContext resource_context;
            auto steady = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3, 4}, 1);
            auto idle   = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3}, 1);
            idle->setIsContextStream(false);
            idle->getSPOutputBuffer()->tokens = torch::tensor({{0, 2}}, torch::kInt32);
            const auto cuda_i32               = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
            GenerateStream::MtpAsyncDeviceState steady_state;
            steady_state.propose_tokens_gpu                = torch::full({1, 1}, 11, cuda_i32);
            steady_state.next_seq_len_gpu                  = torch::full({1}, 6, cuda_i32);
            steady_state.next_seq_len_upper_bound          = 6;
            steady_state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
            steady_state.next_kv_cache_kernel_block_id_gpu = steady_state.next_kv_cache_block_id_gpu.clone();
            steady->setMtpAsyncDeviceState(std::move(steady_state));
            if (pending) {
                steady->incPendingAsyncBookkeeping();
            }
            auto pending_guard = std::shared_ptr<void>(nullptr, [steady, pending](void*) {
                if (pending) {
                    steady->decPendingAsyncBookkeepingAndMaybeRelease();
                }
            });
            GenerateStream::MtpAsyncDeviceState idle_state;
            idle_state.propose_tokens_gpu = torch::full({1, 1}, 22, cuda_i32);
            idle->setMtpAsyncDeviceState(std::move(idle_state));
            MtpBatchStreamProcessor processor(model_config,
                                              PDSepConfig{},
                                              ProfilingDebugLoggingConfig{},
                                              makeProcessorCacheConfig(),
                                              sp_config,
                                              false);
            TensorHolder            holder;
            GptModelInputs          input;
            input.input_lengths = torch::tensor({1, 3}, torch::kInt32);
            // Snapshot rows have a shape-only zero from the generic gatherer.
            input.sequence_lengths   = torch::tensor({0, 2}, torch::kInt32);
            input.combo_position_ids = torch::tensor({0, 0, 0, 2, 2, 2}, torch::kInt32);
            processor.prepareDecodeDraftModelInput(StreamGroups({steady, idle}), input, holder);
            EXPECT_EQ((vector<int>{11, 22}), toVec<int>(input.combo_tokens));
            EXPECT_EQ((vector<int>{5, 2}), toVec<int>(input.sequence_lengths));
            EXPECT_EQ((vector<int>{5, 2}), toVec<int>(input.prefix_lengths));
            EXPECT_EQ((vector<int>{5, 5, 5, 2, 2, 2}), toVec<int>(input.combo_position_ids));
            EXPECT_EQ(pending, steady->hasPendingAsyncBookkeeping());

            GptModelInputs idle_input;
            idle_input.input_lengths      = torch::tensor({3}, torch::kInt32);
            idle_input.sequence_lengths   = torch::tensor({2}, torch::kInt32);
            idle_input.combo_position_ids = torch::tensor({2, 2, 2}, torch::kInt32);
            processor.prepareDecodeDraftModelInput(StreamGroups({idle}), idle_input, holder);
            // The published proposal wins over the deliberately different legacy token,
            // including when the device-state environment switch is off.
            EXPECT_EQ((vector<int>{22}), toVec<int>(idle_input.combo_tokens));
            EXPECT_EQ((vector<int>{2}), toVec<int>(idle_input.prefix_lengths));

            for (bool missing_length : {false, true}) {
                SCOPED_TRACE(missing_length);
                auto incomplete               = steady->getMtpAsyncDeviceState();
                incomplete.propose_tokens_gpu = missing_length ? torch::full({1, 1}, 11, cuda_i32) : torch::Tensor();
                incomplete.next_seq_len_gpu   = missing_length ? torch::Tensor() : torch::full({1}, 6, cuda_i32);
                steady->setMtpAsyncDeviceState(std::move(incomplete));
                GptModelInputs invalid_input;
                invalid_input.input_lengths      = torch::tensor({1}, torch::kInt32);
                invalid_input.sequence_lengths   = torch::tensor({0}, torch::kInt32);
                invalid_input.combo_position_ids = torch::zeros({3}, torch::kInt32);
                EXPECT_THROW(processor.prepareDecodeDraftModelInput(StreamGroups({steady}), invalid_input, holder),
                             std::runtime_error);
            }
        }
    }
}

TEST_F(MtpBatchStreamProcessorTest, DraftCacheWritesRemainContiguousAcrossPreparationPaths) {
    // This test exercises the legacy compact post-rejection path; device-state
    // preparation below is selected by explicitly supplied stream state.
    autil::EnvGuard             stream_async("RTP_LLM_STREAM_ASYNC", "0");
    autil::EnvGuard             device_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "0");
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig logging_config;
    SpeculativeExecutionConfig  sp_config;
    model_config.max_seq_len                           = 4096;
    model_config.vocab_size                            = 16;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 4;
    auto                    cache_config               = test::makeSimpleMhaCacheConfig(1, 4, 2048, rtp_llm::TYPE_FP16);
    MtpBatchStreamProcessor processor(model_config, pd_sep_config, logging_config, cache_config, sp_config, false);

    for (int prompt_len : {465, 2048, 2051}) {
        SCOPED_TRACE(prompt_len);
        ResourceContext resource_context;
        auto            stream =
            createContextStream(model_config, runtime_config, resource_context, vector<int>(prompt_len, 1), 1);
        stream->getSPOutputBuffer()->tokens = torch::tensor({{2, 3}}, torch::kInt32);
        StreamGroups   groups({stream});
        TensorHolder   holder;
        GptModelInputs prefill;
        prefill.combo_tokens   = torch::ones({prompt_len}, torch::kInt32);
        prefill.input_lengths  = torch::tensor({prompt_len}, torch::kInt32);
        prefill.prefix_lengths = torch::tensor({0}, torch::kInt32);
        GptModelOutputs prefill_output;
        prefill_output.all_hidden_states = torch::zeros({prompt_len, 2});
        SamplerOutput sampled;
        sampled.token_ids = torch::tensor({{2}}, torch::kInt32);
        processor.updatePrefillPostDraftModelInput(groups, prefill, prefill_output, sampled, holder);
        ASSERT_EQ((vector<int>{prompt_len}), toVec<int>(prefill.input_lengths));
        ASSERT_EQ((vector<int>{0}), toVec<int>(prefill.prefix_lengths));
        EXPECT_EQ(2, toVec<int>(prefill.combo_tokens).back());
        const int first_unwritten_slot = toVec<int>(prefill.prefix_lengths)[0] + toVec<int>(prefill.input_lengths)[0];

        // Supply the same logical position through CPU, legacy GPU, incomplete
        // GPU state, and complete committed-length state. Physical block IDs
        // and explicit positional coordinates must not be rewritten.
        for (int path = 0; path < 4; ++path) {
            SCOPED_TRACE(path);
            stream->setMtpAsyncDeviceState({});
            stream->getSPOutputBuffer()->propose_tokens_gpu = torch::Tensor();
            GptModelInputs input;
            input.input_lengths            = torch::tensor({prompt_len}, torch::kInt32);
            input.sequence_lengths         = torch::tensor({first_unwritten_slot}, torch::kInt32);
            input.combo_position_ids       = torch::tensor({prompt_len, prompt_len + 1, prompt_len + 2}, torch::kInt32);
            input.kv_cache_block_id        = torch::tensor({{{17, 23}}}, torch::kInt32);
            input.kv_cache_kernel_block_id = input.kv_cache_block_id.clone();
            const auto positions           = input.combo_position_ids.clone();
            const auto block_ids           = input.kv_cache_block_id.clone();
            if (path == 1) {
                stream->getSPOutputBuffer()->propose_tokens_gpu = torch::tensor({{3}}, torch::kInt32).to(torch::kCUDA);
            } else if (path >= 2) {
                GenerateStream::MtpAsyncDeviceState state;
                state.propose_tokens_gpu = torch::tensor({{3}}, torch::kInt32).to(torch::kCUDA);
                if (path == 3) {
                    state.next_seq_len_gpu = torch::tensor({first_unwritten_slot + 1}, torch::kInt32).to(torch::kCUDA);
                    input.sequence_lengths = torch::tensor({99}, torch::kInt32);
                }
                stream->setMtpAsyncDeviceState(std::move(state));
            }
            processor.prepareDecodeDraftModelInput(groups, input, holder);
            EXPECT_EQ((vector<int>{first_unwritten_slot}), toVec<int>(input.sequence_lengths));
            EXPECT_EQ((vector<int>{first_unwritten_slot}), toVec<int>(input.prefix_lengths));
            EXPECT_EQ((vector<int>{3}), toVec<int>(input.combo_tokens));
            EXPECT_TRUE(torch::equal(positions, input.combo_position_ids));
            EXPECT_TRUE(torch::equal(block_ids, input.kv_cache_block_id));
            EXPECT_TRUE(torch::equal(block_ids, input.kv_cache_kernel_block_id));
            GptModelOutputs draft_output;
            draft_output.all_hidden_states = torch::zeros({1, 2});
            processor.updateDecodeDraftModelInput(input, draft_output, torch::tensor({{4}}, torch::kInt32), holder);
            EXPECT_EQ((vector<int>{first_unwritten_slot + 1}), toVec<int>(input.sequence_lengths));
            EXPECT_EQ((vector<int>{first_unwritten_slot}), toVec<int>(input.prefix_lengths));
            EXPECT_EQ(toVec<int>(positions + 1), toVec<int>(input.combo_position_ids));
        }

        stream->setMtpAsyncDeviceState({});
        stream->getSPOutputBuffer()->propose_tokens_gpu = torch::Tensor();
        for (int accepted : {1, 4, 5}) {
            SCOPED_TRACE(accepted);
            GptModelInputs post;
            post.prefix_lengths = torch::tensor({first_unwritten_slot}, torch::kInt32);
            post.input_lengths  = torch::tensor({5}, torch::kInt32);
            speculative::SpeculativeSamplerOutput rejection;
            rejection.accept_len_cpu    = torch::tensor({accepted}, torch::kInt32);
            rejection.accept_tokens_cpu = torch::tensor({{2, 3, 4, 5, 6}}, torch::kInt32);
            GptModelOutputs verified;
            verified.all_hidden_states = torch::zeros({5, 2});
            torch::Tensor selected_hidden;
            processor.updateDecodePostDraftModelInput(post, verified, rejection, 1, selected_hidden, holder);
            ASSERT_EQ((vector<int>{accepted}), toVec<int>(post.input_lengths));
            ASSERT_EQ((vector<int>{first_unwritten_slot}), toVec<int>(post.prefix_lengths));
            const int      next_slot = toVec<int>(post.prefix_lengths)[0] + toVec<int>(post.input_lengths)[0];
            GptModelInputs next;
            next.input_lengths    = torch::tensor({prompt_len}, torch::kInt32);
            next.sequence_lengths = torch::tensor({next_slot}, torch::kInt32);
            processor.prepareDecodeDraftModelInput(groups, next, holder);
            EXPECT_EQ((vector<int>{next_slot}), toVec<int>(next.sequence_lengths));
            EXPECT_EQ((vector<int>{next_slot}), toVec<int>(next.prefix_lengths));
            GenerateStream::MtpAsyncDeviceState state;
            state.propose_tokens_gpu = torch::tensor({{3}}, torch::kInt32).to(torch::kCUDA);
            state.next_seq_len_gpu   = torch::tensor({next_slot + 1}, torch::kInt32).to(torch::kCUDA);
            stream->setMtpAsyncDeviceState(std::move(state));
            next.sequence_lengths = torch::tensor({99}, torch::kInt32);
            processor.prepareDecodeDraftModelInput(groups, next, holder);
            EXPECT_EQ((vector<int>{next_slot}), toVec<int>(next.sequence_lengths));
            EXPECT_EQ((vector<int>{next_slot}), toVec<int>(next.prefix_lengths));
            stream->setMtpAsyncDeviceState({});
        }
    }
}

TEST_F(MtpBatchStreamProcessorTest, DSparkPrefillCommitRequiresTargetFeaturesAndPositiveWidth) {
    constexpr int32_t gamma = 3;

    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    sp_config.type              = SP_TYPE_DSPARK;
    sp_config.gen_num_per_cycle = gamma;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    GptModelInputs model_input;
    model_input.input_lengths  = torch::tensor({3, 2}, torch::kInt32);
    model_input.prefix_lengths = torch::tensor({7, 4}, torch::kInt32);

    auto target_features =
        torch::arange(0, 60, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)).reshape({5, 12});

    model_input.last_hidden_states = target_features;
    EXPECT_NO_THROW(processor.validatePrefillDSparkCommitInput(model_input));

    GptModelInputs no_features     = model_input;
    no_features.last_hidden_states = torch::Tensor();
    EXPECT_THROW(processor.validatePrefillDSparkCommitInput(no_features), std::exception);

    SpeculativeExecutionConfig zero_width_config = sp_config;
    zero_width_config.gen_num_per_cycle          = 0;
    MtpBatchStreamProcessor zero_width(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, zero_width_config, false);
    EXPECT_THROW(zero_width.validatePrefillDSparkCommitInput(model_input), std::exception);
}

TEST_F(MtpBatchStreamProcessorTest, DSparkProposalSelectsGammaLogitsInBothAnchorModes) {
    constexpr int32_t           gamma   = 3;
    constexpr int32_t           mask_id = 12345;
    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    sp_config.type                    = SP_TYPE_DSPARK;
    sp_config.gen_num_per_cycle       = gamma;
    sp_config.sp_dspark_mask_token_id = mask_id;
    mtp::DSparkRoundState round_state{
        torch::tensor({101, 202}, torch::kInt32), torch::tensor({10, 6}, torch::kInt32), {}, {}};
    for (bool sample_from_anchor : {true, false}) {
        SCOPED_TRACE(sample_from_anchor);
        sp_config.sp_dspark_sample_from_anchor = sample_from_anchor;
        MtpBatchStreamProcessor processor(
            model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
        GptModelInputs model_input;
        model_input.last_hidden_states = torch::ones({2, 12}, torch::kFloat32);
        TensorHolder host_holder;
        processor.prepareDSparkProposeModelInput(round_state, model_input, host_holder);

        /** Conditioning-only anchors add a query row; both modes select exactly gamma logits per request. */
        EXPECT_EQ(toVec<int32_t>(model_input.combo_tokens),
                  sample_from_anchor ?
                      (std::vector<int32_t>{101, mask_id, mask_id, 202, mask_id, mask_id}) :
                      (std::vector<int32_t>{101, mask_id, mask_id, mask_id, 202, mask_id, mask_id, mask_id}));
        EXPECT_EQ(toVec<int32_t>(model_input.input_lengths),
                  sample_from_anchor ? (std::vector<int32_t>{3, 3}) : (std::vector<int32_t>{4, 4}));
        EXPECT_EQ(toVec<int32_t>(model_input.lm_output_indexes),
                  sample_from_anchor ? (std::vector<int32_t>{0, 1, 2, 3, 4, 5}) :
                                       (std::vector<int32_t>{1, 2, 3, 5, 6, 7}));
        EXPECT_EQ(toVec<int32_t>(model_input.prefix_lengths), (std::vector<int32_t>{10, 6}));
        EXPECT_FALSE(model_input.last_hidden_states.defined());
    }
}

TEST_F(MtpBatchStreamProcessorTest, testTorchSpecDSparkAnchorProposalAndVerifyWidthsFiveAndSeven) {
    for (const int32_t gamma: {5, 7}) {
        SCOPED_TRACE(gamma);
        ModelConfig                 model_config;
        PDSepConfig                 pd_sep_config;
        ProfilingDebugLoggingConfig logging_config;
        CacheConfig                 cache_config = makeProcessorCacheConfig();
        SpeculativeExecutionConfig  sp_config;
        sp_config.type                         = SP_TYPE_DSPARK;
        sp_config.gen_num_per_cycle            = gamma;
        sp_config.sp_dspark_mask_token_id      = 255;
        sp_config.sp_dspark_sample_from_anchor = true;
        MtpBatchStreamProcessor processor(
            model_config, pd_sep_config, logging_config, cache_config, sp_config, false);

        TensorHolder holder;
        auto anchors = torch::tensor({101, 202}, torch::kInt32).to(torch::kCUDA);
        auto ends    = torch::tensor({10, 20}, torch::kInt32).to(torch::kCUDA);
        auto positions = torch::tensor({10, 20}, torch::kInt32).reshape({2, 1}).to(torch::kCUDA);
        mtp::DSparkRoundState round{anchors, ends, positions};
        GptModelInputs              propose_input;
        mtp::DSparkProposeInputBuffers propose_buffers;
        mtp::prepareDSparkProposeInput(propose_input,
                                       round,
                                       /*propose_step=*/static_cast<size_t>(gamma),
                                       /*mask_token_id=*/255,
                                       /*sample_from_anchor=*/true,
                                       propose_buffers,
                                       holder);
        std::vector<int32_t> expected_propose;
        for (const int32_t anchor: {101, 202}) {
            expected_propose.push_back(anchor);
            expected_propose.insert(expected_propose.end(), gamma - 1, 255);
        }
        EXPECT_EQ(expected_propose, toVec<int32_t>(propose_input.combo_tokens));
        EXPECT_EQ((std::vector<int32_t>{gamma, gamma}),
                  toVec<int32_t>(propose_input.input_lengths));
        EXPECT_EQ(gamma * 2, propose_input.lm_output_indexes.numel());

        auto proposals =
            torch::arange(1, gamma * 2 + 1, torch::kInt32).reshape({2, gamma}).to(torch::kCUDA);
        GptModelInputs verify_input;
        processor.prepareDSparkTargetVerifyModelInput(round, verify_input, proposals, holder);
        std::vector<int32_t> expected_verify{101};
        for (int32_t token = 1; token <= gamma; ++token) {
            expected_verify.push_back(token);
        }
        expected_verify.push_back(202);
        for (int32_t token = gamma + 1; token <= gamma * 2; ++token) {
            expected_verify.push_back(token);
        }
        EXPECT_EQ(expected_verify, toVec<int32_t>(verify_input.combo_tokens));
        EXPECT_EQ((std::vector<int32_t>{gamma + 1, gamma + 1}),
                  toVec<int32_t>(verify_input.input_lengths));
        EXPECT_EQ((gamma + 1) * 2, verify_input.lm_output_indexes.numel());
        EXPECT_TRUE(verify_input.is_target_verify);
    }
}

TEST_F(MtpBatchStreamProcessorTest, DFlashSevenProposalsExcludeAnchorAndPreserveCommitGeometry) {
    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    sp_config.type                         = SP_TYPE_DFLASH;
    sp_config.gen_num_per_cycle            = 7;
    sp_config.sp_dspark_mask_token_id      = 255;
    sp_config.sp_dspark_sample_from_anchor = false;
    MtpBatchStreamProcessor processor(model_config, pd_sep_config, logging_config, cache_config, sp_config, false);

    GptModelInputs input;
    TensorHolder   holder;
    mtp::DSparkRoundState round{torch::tensor({101, 255}, torch::kInt32),
                                torch::tensor({4096, 8192}, torch::kInt32)};
    mtp::DSparkProposeInputBuffers propose_buffers;
    mtp::prepareDSparkProposeInput(input,
                                   round,
                                   /*propose_step=*/7,
                                   /*mask_token_id=*/255,
                                   /*sample_from_anchor=*/false,
                                   propose_buffers,
                                   holder);
    EXPECT_EQ((std::vector<int32_t>{101, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255}),
              toVec<int32_t>(input.combo_tokens));
    EXPECT_EQ((std::vector<int32_t>{8, 8}), toVec<int32_t>(input.input_lengths));
    EXPECT_EQ((std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15}),
              toVec<int32_t>(input.lm_output_indexes));
    EXPECT_EQ((std::vector<int32_t>{4096, 8192}), toVec<int32_t>(input.prefix_lengths));

    auto       features = torch::randn({16, 12}, torch::TensorOptions().device(torch::kCUDA));
    const auto tokens   = input.combo_tokens.clone();
    processor.updateDecodePostDSparkCommitInput(input, features, 2);
    EXPECT_TRUE(input.is_target_verify);
    EXPECT_TRUE(torch::equal(input.combo_tokens, tokens));
    EXPECT_TRUE(torch::equal(input.last_hidden_states, features));
    EXPECT_EQ((std::vector<int32_t>{8, 8}), toVec<int32_t>(input.input_lengths));
    EXPECT_EQ((std::vector<int32_t>{4096, 8192}), toVec<int32_t>(input.prefix_lengths));
}

TEST_F(MtpBatchStreamProcessorTest, testDSparkPrepareAndVerifyUsePerStreamDeviceState) {
    constexpr int32_t gamma = 3;

    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 256;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.type                                     = SP_TYPE_DSPARK;
    sp_config.gen_num_per_cycle                        = gamma;
    sp_config.sp_dspark_mask_token_id                  = 255;

    ResourceContext resource_context;

    auto steady_stream = createContextStream(model_config, runtime_config, resource_context, {10, 11}, 1);
    auto fresh_stream  = createContextStream(model_config, runtime_config, resource_context, {20, 21, 22}, 2);
    steady_stream->setIsContextStream(false);
    fresh_stream->setIsContextStream(false);
    steady_stream->setContextPositionIds(torch::tensor({1, 1, 1, 2, 2, 2}, torch::kInt32));
    fresh_stream->setContextPositionIds(torch::tensor({100, 101, 102, 110, 111, 112, 120, 121, 122}, torch::kInt32));

    // The steady stream's host token/length deliberately trail the state
    // published before its previous bookkeeping worker. The fresh stream has
    // no previous round and therefore legitimately falls back to host state.
    GenerateStream::MtpAsyncDeviceState steady_state;
    steady_state.accept_len_gpu        = torch::tensor({2}, torch::kInt32).to(torch::kCUDA);
    steady_state.accept_tokens_gpu     = torch::tensor({{101, 102, 0, 0}}, torch::kInt32).to(torch::kCUDA);
    steady_state.next_seq_len_gpu      = torch::tensor({10}, torch::kInt32).to(torch::kCUDA);
    steady_state.next_position_ids_gpu = torch::tensor({30, 40, 50}, torch::kInt32).to(torch::kCUDA);
    steady_stream->setMtpAsyncDeviceState(std::move(steady_state));

    StreamGroups   stream_groups({steady_stream, fresh_stream});
    GptModelInputs model_input;
    model_input.sequence_lengths     = torch::tensor({1, 2}, torch::kInt32);
    model_input.engram_token_windows = torch::tensor({{102, 101, 11, 10}, {22, 21, 20, -1}}, torch::kInt32);

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder host_holder;
    auto         round_state    = processor.buildDSparkRoundState(stream_groups, model_input, host_holder);
    auto         proposal_input = model_input;
    processor.prepareDSparkProposeModelInput(round_state, proposal_input, host_holder);

    EXPECT_EQ((std::vector<int32_t>{102, 22}), toVec<int32_t>(round_state.anchors));
    EXPECT_EQ((std::vector<int32_t>{9, 2}), toVec<int32_t>(round_state.committed_ends));
    EXPECT_EQ((std::vector<int32_t>{102, 255, 255, 22, 255, 255}), toVec<int32_t>(proposal_input.combo_tokens));
    EXPECT_EQ((std::vector<int32_t>{gamma, gamma}), toVec<int32_t>(proposal_input.input_lengths));
    EXPECT_EQ((std::vector<int32_t>{9, 2}), toVec<int32_t>(proposal_input.prefix_lengths));
    EXPECT_EQ((std::vector<int32_t>{30, 40, 50, 31, 41, 51, 32, 42, 52, 122, 122, 122, 123, 123, 123, 124, 124, 124}),
              toVec<int32_t>(proposal_input.combo_position_ids));
    EXPECT_TRUE(proposal_input.combo_position_ids.is_cuda());
    EXPECT_FALSE(proposal_input.engram_token_windows.defined());
    EXPECT_EQ(toVec<int32_t>(model_input.engram_token_windows),
              (std::vector<int32_t>{102, 101, 11, 10, 22, 21, 20, -1}));
    EXPECT_FALSE(model_input.combo_tokens.defined());
    EXPECT_FALSE(model_input.combo_position_ids.defined());

    auto target_prepare_input = proposal_input;
    processor.expandDSparkTargetVerifyPositionIdsFromProposal(target_prepare_input);
    EXPECT_EQ((std::vector<int32_t>{30,  40,  50,  31,  41,  51,  32,  42,  52,  33,  43,  53,
                                    122, 122, 122, 123, 123, 123, 124, 124, 124, 125, 125, 125}),
              toVec<int32_t>(target_prepare_input.combo_position_ids));

    auto proposals = torch::tensor({{31, 32, 33}, {41, 42, 43}}, torch::kInt32).to(torch::kCUDA);
    processor.prepareDSparkTargetVerifyModelInput(round_state, model_input, proposals, host_holder);
    EXPECT_EQ((std::vector<int32_t>{102, 31, 32, 33, 22, 41, 42, 43}), toVec<int32_t>(model_input.combo_tokens));
    EXPECT_EQ((std::vector<int32_t>{gamma + 1, gamma + 1}), toVec<int32_t>(model_input.input_lengths));
    EXPECT_EQ((std::vector<int32_t>{9, 2}), toVec<int32_t>(model_input.prefix_lengths));
    EXPECT_EQ((std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7}), toVec<int32_t>(model_input.lm_output_indexes));
    EXPECT_EQ((std::vector<int32_t>{30,  40,  50,  31,  41,  51,  32,  42,  52,  33,  43,  53,
                                    122, 122, 122, 123, 123, 123, 124, 124, 124, 125, 125, 125}),
              toVec<int32_t>(model_input.combo_position_ids));
    EXPECT_EQ(toVec<int32_t>(model_input.engram_token_windows),
              (std::vector<int32_t>{102, 101, 11, 10, 31, 102, 101, 11, 32, 31, 102, 101, 33, 32, 31, 102,
                                    22,  21,  20, -1, 41, 22,  21,  20, 42, 41, 22,  21,  43, 42, 41, 22}));
}

TEST_F(MtpBatchStreamProcessorTest, testDSparkDecodeCommitPreservesDenseVerifyGeometry) {
    constexpr int32_t gamma = 3;

    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    sp_config.type              = SP_TYPE_DSPARK;
    sp_config.gen_num_per_cycle = gamma;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    GptModelInputs model_input;
    model_input.combo_tokens      = torch::tensor({11, 12, 13, 14, 21, 22, 23, 24}, torch::kInt32);
    model_input.input_lengths     = torch::tensor({gamma + 1, gamma + 1}, torch::kInt32);
    model_input.prefix_lengths    = torch::tensor({7, 15}, torch::kInt32);
    model_input.lm_output_indexes = torch::tensor({3, 7}, torch::kInt32);
    /** Target forward clears this flag; the decode COMMIT wrapper must restore it. */
    model_input.is_target_verify = false;
    const auto combo_tokens      = model_input.combo_tokens.clone();
    const auto input_lengths     = model_input.input_lengths.clone();
    const auto prefix_lengths    = model_input.prefix_lengths.clone();
    const auto lm_output_indexes = model_input.lm_output_indexes.clone();
    const auto target_features =
        torch::arange(0, 48, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)).reshape({8, 6});

    processor.updateDecodePostDSparkCommitInput(model_input, target_features, 2);

    EXPECT_TRUE(torch::equal(model_input.combo_tokens, combo_tokens));
    EXPECT_TRUE(torch::equal(model_input.input_lengths, input_lengths));
    EXPECT_TRUE(torch::equal(model_input.prefix_lengths, prefix_lengths));
    EXPECT_TRUE(torch::equal(model_input.lm_output_indexes, lm_output_indexes));
    EXPECT_TRUE(torch::equal(model_input.last_hidden_states, target_features));
    EXPECT_TRUE(model_input.is_target_verify);
}

TEST_F(MtpBatchStreamProcessorTest, testUpdatePrefillPostDraftModelInput) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 1;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);
    GenerateStreamPtr stream3 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 3);
    GenerateStreamPtr middle_stream =
        createContextStream(model_config, runtime_config, resource_context, {1, 2, 3}, 4);
    middle_stream->setChunkSize(2);
    ASSERT_TRUE(middle_stream->isMiddleChunk());

    std::list<GenerateStreamPtr> streams{stream1, stream2, stream3, middle_stream};
    auto                         stream_groups = StreamGroups(streams);

    auto processor = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
    EXPECT_TRUE(model_input_status.ok());

    auto& model_input = model_input_status.value();

    GptModelOutputs model_output;
    model_output.all_hidden_states = torch::zeros({7, 2}, torch::kFloat32);

    SamplerOutput sampler_output;
    sampler_output.token_ids =
        torch::tensor({1, -2, 2, 1, 2, 3, 3, 2, 1, 0, 1, 2}, torch::kInt32).reshape({4, 3}).cuda();
    const auto sampled_before = sampler_output.token_ids.clone();

    processor.updatePrefillPostDraftModelInput(stream_groups, model_input, model_output, sampler_output, holder);

    auto        combo_tokens        = model_input.combo_tokens;
    vector<int> expect_combo_tokens = {2, 2, 3, 2, 1, 2, 3};
    EXPECT_EQ(expect_combo_tokens, toVec<int>(combo_tokens));
    EXPECT_TRUE(combo_tokens.is_cuda());
    EXPECT_TRUE(torch::equal(sampler_output.token_ids, sampled_before));
}
TEST_F(MtpBatchStreamProcessorTest, testUpdatePrefillPostDraftModelInputShiftsComboPositionIds) {
    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 2;
    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;
    auto            stream1 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 1);
    auto            stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3}, 2);
    auto            middle_stream =
        createContextStream(model_config, runtime_config, resource_context, {1, 2, 3, 0}, 3);
    stream1->setContextPositionIds(torch::tensor({100, 101, 102, 110, 111, 112}, torch::kInt32));
    stream2->setContextPositionIds(torch::tensor({200, 201, 202, 210, 211, 212, 220, 221, 222}, torch::kInt32));
    middle_stream->setContextPositionIds(
        torch::tensor({300, 301, 302, 310, 311, 312, 320, 321, 322, 330, 331, 332}, torch::kInt32));
    middle_stream->setChunkSize(2);
    ASSERT_TRUE(middle_stream->isMiddleChunk());
    auto           stream_groups = StreamGroups({stream1, stream2, middle_stream});
    GptModelInputs model_input;
    model_input.input_lengths = torch::tensor({2, 3, 2}, torch::kInt32);
    model_input.combo_tokens  = torch::tensor({10, 11, 20, 21, 22, 30, 31}, torch::kInt32);
    model_input.combo_position_ids =
        torch::tensor({100, 101, 102, 110, 111, 112, 200, 201, 202, 210, 211, 212,
                       220, 221, 222, 300, 301, 302, 310, 311, 312},
                      torch::kInt32);
    GptModelOutputs model_output;
    model_output.all_hidden_states = torch::zeros({7, 2}, torch::kFloat32);
    SamplerOutput sampler_output;
    sampler_output.token_ids = torch::tensor({1, -2, 12, 1, 2, 23, 3, 2, 1}, torch::kInt32).reshape({3, 3});
    TensorHolder holder;
    processor.updatePrefillPostDraftModelInput(stream_groups, model_input, model_output, sampler_output, holder);
    EXPECT_EQ((vector<int>{11, 12, 21, 22, 23, 31, 3}), toVec<int>(model_input.combo_tokens));
    EXPECT_EQ((vector<int>{110, 111, 112, 112, 112, 112,
                           210, 211, 212, 220, 221, 222, 222, 222, 222,
                           310, 311, 312, 320, 321, 322}),
              toVec<int>(model_input.combo_position_ids));
}

TEST_F(MtpBatchStreamProcessorTest, testUpdateDecodePostDraftModelInput) {
    unsetenv("RTP_LLM_STREAM_ASYNC");
    unsetenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 2;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    auto stream_groups = StreamGroups({stream1, stream2});

    auto processor = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
    EXPECT_TRUE(model_input_status.ok());

    auto& model_input            = model_input_status.value();
    model_input.is_target_verify = true;

    speculative::SpeculativeSamplerOutput spec_decode_output;
    spec_decode_output.accept_len_cpu    = torch::tensor({3, 1}, torch::kInt32);
    spec_decode_output.accept_tokens_cpu = torch::tensor({{2, 3, 1}, {2, 0, 0}}, torch::kInt32);
    spec_decode_output.accept_len        = spec_decode_output.accept_len_cpu.to(torch::kCUDA);
    spec_decode_output.accept_tokens     = spec_decode_output.accept_tokens_cpu.to(torch::kCUDA);

    torch::Tensor hidden_states_d_t;

    GptModelOutputs model_output;
    model_output.all_hidden_states =
        torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f}, torch::kFloat32)
            .reshape({6, 2});

    processor.updateDecodePostDraftModelInput(
        model_input, model_output, spec_decode_output, stream_groups.size(), hidden_states_d_t, holder);

    auto        combo_tokens        = model_input.combo_tokens.cpu();
    vector<int> expect_combo_tokens = {2, 3, 1, 2};
    EXPECT_EQ(expect_combo_tokens, toVec<int>(combo_tokens));

    auto        input_lengths        = model_input.input_lengths;
    vector<int> expect_input_lengths = {3, 1};
    EXPECT_EQ(expect_input_lengths, toVec<int>(input_lengths));

    auto        lm_output_indexes        = model_input.lm_output_indexes.cpu();
    vector<int> expect_lm_output_indexes = {2, 3};
    EXPECT_EQ(expect_lm_output_indexes, toVec<int>(lm_output_indexes));

    auto          last_hidden_states        = model_input.last_hidden_states;
    vector<float> expect_last_hidden_states = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 1.1f, 1.2f};
    EXPECT_EQ(expect_last_hidden_states, toVec<float>(last_hidden_states));
    EXPECT_FALSE(model_input.is_target_verify);
}

TEST_F(MtpBatchStreamProcessorTest, testUpdateDecodePostDraftModelInputKeepsDenseDeviceState) {
    setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1", 1);
    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 2;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    GptModelInputs model_input;
    model_input.is_target_verify = true;
    model_input.input_lengths    = torch::tensor({3, 3}, torch::kInt32).to(torch::kCUDA);
    model_input.prefix_lengths   = torch::tensor({7, 11}, torch::kInt32).to(torch::kCUDA);
    model_input.sequence_lengths = torch::empty({0}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    model_input.combo_position_ids =
        torch::tensor({10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62}, torch::kInt32)
            .to(torch::kCUDA);
    const auto                            dense_position_ids = model_input.combo_position_ids.clone();
    speculative::SpeculativeSamplerOutput spec_decode_output;
    // Exercise both ends of the legal interval [1, gamma + 1]. Device state
    // deliberately keeps the verify rows dense; the output indexes carry the
    // per-stream accepted boundary into the next draft prefill.
    spec_decode_output.accept_len    = torch::tensor({1, 3}, torch::kInt32).to(torch::kCUDA);
    spec_decode_output.accept_tokens = torch::tensor({{2, 0, 0}, {2, 3, 1}}, torch::kInt32).to(torch::kCUDA);
    GptModelOutputs model_output;
    model_output.all_hidden_states =
        torch::tensor({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f}, torch::kFloat32)
            .reshape({6, 2})
            .to(torch::kCUDA);
    torch::Tensor hidden_states_d_t;
    TensorHolder  holder;

    processor.updateDecodePostDraftModelInput(
        model_input, model_output, spec_decode_output, 2, hidden_states_d_t, holder);

    EXPECT_TRUE(model_input.combo_tokens.is_cuda());
    EXPECT_EQ((vector<int>{2, 0, 0, 2, 3, 1}), toVec<int>(model_input.combo_tokens));
    EXPECT_EQ((vector<int>{3, 3}), toVec<int>(model_input.input_lengths));
    EXPECT_EQ((vector<int>{7, 11}), toVec<int>(model_input.prefix_lengths));
    EXPECT_EQ(0, model_input.sequence_lengths.numel());
    EXPECT_TRUE(model_input.lm_output_indexes.is_cuda());
    EXPECT_EQ((vector<int>{0, 5}), toVec<int>(model_input.lm_output_indexes));
    EXPECT_TRUE(torch::equal(model_input.combo_position_ids, dense_position_ids));
    EXPECT_EQ(6, model_input.last_hidden_states.size(0));
    EXPECT_TRUE(torch::equal(hidden_states_d_t, model_output.all_hidden_states));
    EXPECT_FALSE(model_input.is_target_verify);
    unsetenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
}

TEST_F(MtpBatchStreamProcessorTest, testUpdateDecodePostDraftModelInputCompactsComboPositionIds) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 2;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);
    GenerateStreamPtr stream3 = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3}, 3);

    auto stream_groups = StreamGroups({stream1, stream2, stream3});

    auto processor = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
    EXPECT_TRUE(model_input_status.ok());

    auto& model_input              = model_input_status.value();
    model_input.prefix_lengths     = torch::tensor({7, 11, 13}, torch::kInt32);
    model_input.sequence_lengths   = torch::empty({0}, torch::kInt32);
    model_input.combo_position_ids = torch::tensor(
        {10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62, 70, 71, 72, 80, 81, 82, 90, 91, 92},
        torch::kInt32);

    speculative::SpeculativeSamplerOutput spec_decode_output;
    spec_decode_output.accept_len_cpu    = torch::tensor({3, 2, 1}, torch::kInt32);
    spec_decode_output.accept_tokens_cpu = torch::tensor({{2, 3, 1}, {2, 3, 0}, {2, 0, 0}}, torch::kInt32);
    spec_decode_output.accept_len        = spec_decode_output.accept_len_cpu.to(torch::kCUDA);
    spec_decode_output.accept_tokens     = spec_decode_output.accept_tokens_cpu.to(torch::kCUDA);

    torch::Tensor hidden_states_d_t;

    GptModelOutputs model_output;
    model_output.all_hidden_states = torch::tensor({0.1f,
                                                    0.2f,
                                                    0.3f,
                                                    0.4f,
                                                    0.5f,
                                                    0.6f,
                                                    1.1f,
                                                    1.2f,
                                                    1.3f,
                                                    1.4f,
                                                    1.5f,
                                                    1.6f,
                                                    2.1f,
                                                    2.2f,
                                                    2.3f,
                                                    2.4f,
                                                    2.5f,
                                                    2.6f},
                                                   torch::kFloat32)
                                         .reshape({9, 2});

    processor.updateDecodePostDraftModelInput(
        model_input, model_output, spec_decode_output, stream_groups.size(), hidden_states_d_t, holder);

    EXPECT_EQ((vector<int>{2, 3, 1, 2, 3, 2}), toVec<int>(model_input.combo_tokens));
    EXPECT_EQ((vector<int>{3, 2, 1}), toVec<int>(model_input.input_lengths));
    EXPECT_EQ((vector<int>{7, 11, 13}), toVec<int>(model_input.prefix_lengths));
    EXPECT_EQ(0, model_input.sequence_lengths.numel());
    EXPECT_EQ((vector<int>{2, 4, 5}), toVec<int>(model_input.lm_output_indexes));
    // PyWrappedModel prefixes this cumsum with zero to build cu_seqlens.
    EXPECT_EQ((vector<int>{3, 5, 6}), toVec<int>(model_input.input_lengths.cumsum(0, torch::kInt32)));
    EXPECT_EQ(6, model_input.last_hidden_states.size(0));
    auto        combo_position_ids        = model_input.combo_position_ids;
    vector<int> expect_combo_position_ids = {10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 70, 71, 72};
    EXPECT_EQ(expect_combo_position_ids, toVec<int>(combo_position_ids));
}

TEST_F(MtpBatchStreamProcessorTest, testUpdateDecodeDraftModelInputKeepsCudaLengthsAndPositionDevice) {
    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;

    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 4;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    for (bool cuda_lengths : {false, true}) {
        for (const std::string positions : {"none", "cpu", "cuda"}) {
            SCOPED_TRACE(::testing::Message() << "cuda_lengths=" << cuda_lengths << ", positions=" << positions);
            GptModelInputs model_input;
            model_input.combo_tokens = torch::tensor({11, 21}, torch::kInt32).cuda();
            model_input.sequence_lengths =
                torch::tensor({5, 7}, torch::kInt32).to(cuda_lengths ? torch::kCUDA : torch::kCPU);
            model_input.prefix_lengths = model_input.sequence_lengths;
            if (positions != "none") {
                model_input.combo_position_ids = torch::tensor({5, 6, 7, 10, 11, 12}, torch::kInt32)
                                                     .to(positions == "cuda" ? torch::kCUDA : torch::kCPU);
            }
            TensorHolder holder;
            for (int step = 1; step <= 2; ++step) {
                const auto      previous_lengths   = model_input.sequence_lengths;
                const auto      previous_positions = model_input.combo_position_ids;
                GptModelOutputs model_output;
                model_output.all_hidden_states = torch::full({2, 2}, static_cast<float>(step)).cuda();
                auto draft_token_ids = torch::tensor({11 + step, 21 + step}, torch::kInt32).reshape({2, 1}).cuda();

                processor.updateDecodeDraftModelInput(model_input, model_output, draft_token_ids, holder);

                EXPECT_EQ((vector<int>{11 + step, 21 + step}), toVec<int>(model_input.combo_tokens));
                EXPECT_TRUE(model_input.sequence_lengths.is_cuda());
                EXPECT_EQ(model_input.sequence_lengths.scalar_type(), torch::kInt32);
                EXPECT_EQ((vector<int64_t>{2}), model_input.sequence_lengths.sizes().vec());
                EXPECT_EQ((vector<int>{5 + step, 7 + step}), toVec<int>(model_input.sequence_lengths));
                EXPECT_EQ((vector<int>{4 + step, 6 + step}), toVec<int>(previous_lengths));
                EXPECT_EQ((vector<int>{5, 7}), toVec<int>(model_input.prefix_lengths));
                EXPECT_EQ(model_input.last_hidden_states.data_ptr(), model_output.all_hidden_states.data_ptr());
                EXPECT_TRUE(
                    torch::equal(model_input.last_hidden_states.cpu(), torch::full({2, 2}, static_cast<float>(step))));
                if (positions == "none") {
                    EXPECT_FALSE(model_input.combo_position_ids.defined());
                } else {
                    EXPECT_EQ(model_input.combo_position_ids.device(), previous_positions.device());
                    EXPECT_EQ(model_input.combo_position_ids.scalar_type(), torch::kInt32);
                    EXPECT_EQ((vector<int64_t>{6}), model_input.combo_position_ids.sizes().vec());
                    EXPECT_EQ(model_input.combo_position_ids.is_pinned(), positions == "cpu");
                    EXPECT_EQ((vector<int>{5 + step, 6 + step, 7 + step, 10 + step, 11 + step, 12 + step}),
                              toVec<int>(model_input.combo_position_ids));
                    EXPECT_EQ((vector<int>{4 + step, 5 + step, 6 + step, 9 + step, 10 + step, 11 + step}),
                              toVec<int>(previous_positions));
                }
            }
        }
    }
}

#if USING_CUDA
TEST_F(MtpBatchStreamProcessorTest, DraftPositionUpdatesStayOnCudaWithoutMutatingPreviousSteps) {
    ModelConfig model_config;
    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 32;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    SpeculativeExecutionConfig sp_config;
    sp_config.gen_num_per_cycle = 4;
    MtpBatchStreamProcessor processor(
        model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, makeProcessorCacheConfig(), sp_config, false);
    auto                       cuda_stream = c10::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard stream_guard(cuda_stream);
    GptModelInputs             input;
    input.combo_tokens                 = torch::tensor({11, 21}, torch::kInt32).cuda();
    input.sequence_lengths             = torch::tensor({5, 7}, torch::kInt32).cuda();
    input.prefix_lengths               = input.sequence_lengths;
    input.combo_position_ids           = torch::tensor({5, 6, 7, 10, 11, 12}, torch::kInt32).cuda();
    const auto      original_positions = input.combo_position_ids;
    GptModelOutputs output;
    output.all_hidden_states = torch::zeros({2, 2}, torch::TensorOptions().device(torch::kCUDA));
    auto         tokens      = torch::tensor({{12}, {22}}, torch::kInt32).cuda();
    TensorHolder holder;
    processor.updateDecodeDraftModelInput(input, output, tokens, holder);
    EXPECT_TRUE(input.combo_position_ids.is_cuda());
    const auto first_step_positions = input.combo_position_ids;
    processor.updateDecodeDraftModelInput(input, output, tokens, holder);
    EXPECT_EQ(original_positions.device(), input.combo_position_ids.device());
    EXPECT_EQ(torch::kInt32, input.combo_position_ids.scalar_type());
    EXPECT_EQ(6, input.combo_position_ids.numel());
    cuda_stream.synchronize();
    EXPECT_EQ((vector<int>{5, 6, 7, 10, 11, 12}), toVec<int>(original_positions));
    EXPECT_EQ((vector<int>{6, 7, 8, 11, 12, 13}), toVec<int>(first_step_positions));
    EXPECT_EQ((vector<int>{7, 8, 9, 12, 13, 14}), toVec<int>(input.combo_position_ids));
    EXPECT_EQ((vector<int>{7, 9}), toVec<int>(input.sequence_lengths));
    EXPECT_EQ((vector<int>{5, 7}), toVec<int>(input.prefix_lengths));
}
#endif

TEST_F(MtpBatchStreamProcessorTest, testExpandTargetVerifyPositionIdsInitializesNonDriverPlaceholder) {
    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;

    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 2;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    GptModelInputs model_input;
    model_input.combo_position_ids = torch::tensor({5, 6, 7, 10, 11, 12}, torch::kInt32);
    auto empty_stream_groups       = StreamGroups(std::list<GenerateStreamPtr>{});

    processor.expandTargetVerifyPositionIds(empty_stream_groups, model_input);

    EXPECT_EQ(18, model_input.combo_position_ids.numel());
    EXPECT_EQ((vector<int>{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}),
              toVec<int>(model_input.combo_position_ids));
}

#if USING_CUDA
TEST_F(MtpBatchStreamProcessorTest, testDevicePrefixPositionUploadsSurvivePinnedReuseOnNondefaultStream) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config           = makeProcessorCacheConfig();
    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 1;
    ResourceContext resource_context;
    auto            stream = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3, 4}, 1);
    stream->setContextPositionIds(torch::tensor({0, 0, 0, 1, 1, 1, 7, 9, 8, 10, 12, 11}, torch::kInt32));
    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    auto                  cuda_stream = c10::cuda::getStreamFromPool();
    vector<torch::Tensor> outputs;
    {
        c10::cuda::CUDAStreamGuard guard(cuda_stream);
        for (int step = 0; step < 32; ++step) {
            GptModelInputs input;
            input.combo_position_ids = torch::zeros({3}, torch::kInt32);
            auto prefix = torch::full({1}, 20 + step, torch::TensorOptions(torch::kInt32).device(torch::kCUDA));
            processor.expandTargetVerifyPositionIds(StreamGroups({stream}), input, prefix);
            outputs.push_back(input.combo_position_ids);
            // Reuse similarly sized pinned allocations after the function's
            // temporary owners die, before any test-side synchronization.
            for (int reuse = 0; reuse < 4; ++reuse) {
                auto scratch = torch::empty({6}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
                scratch.fill_(-999);
            }
        }
    }
    cuda_stream.synchronize();
    for (int step = 0; step < 32; ++step) {
        EXPECT_EQ((vector<int>{29 + step, 29 + step, 29 + step, 30 + step, 30 + step, 30 + step}),
                  toVec<int>(outputs[step]));
    }
}
#endif

TEST_F(MtpBatchStreamProcessorTest, testExpandTargetVerifyPositionIdsUsesDeviceReceiverForDeviceState) {
    ModelConfig                 model_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    SpeculativeExecutionConfig  sp_config;
    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 4;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 2;
    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    auto           empty_stream_groups = StreamGroups(std::list<GenerateStreamPtr>{});
    GptModelInputs input;
    input.combo_position_ids = torch::tensor({5, 6, 7, 10, 11, 12}, torch::kInt32);
    auto prefix              = torch::tensor({19, 31}, torch::kInt32).to(torch::kCUDA);
    processor.expandTargetVerifyPositionIds(empty_stream_groups, input, prefix);
    ASSERT_TRUE(input.combo_position_ids.is_cuda());
    EXPECT_EQ(input.combo_position_ids.device(), prefix.device());
    EXPECT_EQ(input.combo_position_ids.scalar_type(), torch::kInt32);
    EXPECT_TRUE(input.combo_position_ids.is_contiguous());
    EXPECT_EQ(input.combo_position_ids.numel(), 18);
    EXPECT_EQ(vector<int>(18, 0), toVec<int>(input.combo_position_ids));
    // The whole receive buffer can be overwritten by the rank-0 CUDA payload.
    auto positions = torch::arange(18, prefix.options());
    input.combo_position_ids.copy_(positions);
    EXPECT_EQ(toVec<int>(positions), toVec<int>(input.combo_position_ids));

    input.combo_position_ids = torch::zeros({6}, torch::kInt32);
    EXPECT_ANY_THROW(processor.expandTargetVerifyPositionIds(
        empty_stream_groups, input, torch::tensor({1}, torch::kInt32).to(torch::kCUDA)));
}

TEST_F(MtpBatchStreamProcessorTest, testUpdateOneStepDraftSamplerOutput) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 1;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    stream1->getSPOutputBuffer()->all_probs = torch::tensor({{0.1f, 0.2f, 0.3f, 0.4f}});
    stream2->getSPOutputBuffer()->all_probs = torch::tensor({{0.5f, 0.6f, 0.7f, 0.8f}});
    stream1->getSPOutputBuffer()->tokens    = torch::tensor({1, 2}, torch::kInt32).reshape({1, 2});
    stream2->getSPOutputBuffer()->tokens    = torch::tensor({2, 3}, torch::kInt32).reshape({1, 2});

    auto stream_groups = StreamGroups({stream1, stream2});
    auto processor     = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    torch::Tensor draft_token_probs_d_t;
    SamplerOutput sampler_output;
    TensorHolder  holder;

    processor.updateOneStepDraftSamplerOutput(stream_groups, sampler_output, draft_token_probs_d_t, holder);

    vector<int> expect_token_ids = {2, 3};
    EXPECT_EQ(expect_token_ids, toVec<int>(sampler_output.token_ids));

    vector<float> expect_all_probs = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
    EXPECT_EQ(expect_all_probs, toVec<float>(sampler_output.all_probs));
}

TEST_F(MtpBatchStreamProcessorTest, testUpdateOneStepDraftSamplerOutputFromDeviceState) {
    setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1", 1);

    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 1;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    stream1->getSPOutputBuffer()->all_probs = torch::tensor({{0.1f, 0.2f, 0.3f, 0.4f}});
    stream2->getSPOutputBuffer()->all_probs = torch::tensor({{0.5f, 0.6f, 0.7f, 0.8f}});
    stream1->getSPOutputBuffer()->tokens    = torch::tensor({1, 2}, torch::kInt32).reshape({1, 2});
    stream2->getSPOutputBuffer()->tokens    = torch::tensor({2, 3}, torch::kInt32).reshape({1, 2});

    GenerateStream::MtpAsyncDeviceState state1;
    state1.propose_tokens_gpu  = torch::tensor({{3}}, torch::kInt32).to(torch::kCUDA);
    state1.draft_all_probs_gpu = torch::tensor({{0.9f, 0.8f, 0.7f, 0.6f}}).to(torch::kCUDA);
    stream1->setMtpAsyncDeviceState(std::move(state1));

    GenerateStream::MtpAsyncDeviceState state2;
    state2.propose_tokens_gpu  = torch::tensor({{1}}, torch::kInt32).to(torch::kCUDA);
    state2.draft_all_probs_gpu = torch::tensor({{0.4f, 0.3f, 0.2f, 0.1f}}).to(torch::kCUDA);
    stream2->setMtpAsyncDeviceState(std::move(state2));

    auto stream_groups = StreamGroups({stream1, stream2});
    auto processor     = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    torch::Tensor draft_token_probs_d_t;
    SamplerOutput sampler_output;
    TensorHolder  holder;

    processor.updateOneStepDraftSamplerOutput(stream_groups, sampler_output, draft_token_probs_d_t, holder);

    vector<int> expect_token_ids = {3, 1};
    EXPECT_TRUE(sampler_output.token_ids.is_cuda());
    EXPECT_EQ(expect_token_ids, toVec<int>(sampler_output.token_ids));

    vector<float> expect_all_probs = {0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1};
    EXPECT_TRUE(sampler_output.all_probs.is_cuda());
    EXPECT_EQ(expect_all_probs, toVec<float>(sampler_output.all_probs));

    unsetenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
}

TEST_F(MtpBatchStreamProcessorTest, updateMultiStepDraftSamplerOutput) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 3;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,

                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    stream1->getSPOutputBuffer()->all_probs = torch::tensor({{0.1f, 0.2f, 0.3f, 0.4f}});
    stream2->getSPOutputBuffer()->all_probs = torch::tensor({{0.5f, 0.6f, 0.7f, 0.8f}});
    stream1->getSPOutputBuffer()->tokens    = torch::tensor({1, 2}, torch::kInt32).reshape({1, 2});
    stream2->getSPOutputBuffer()->tokens    = torch::tensor({2, 3}, torch::kInt32).reshape({1, 2});

    auto output_token_probs_1 =
        torch::tensor({1.1f, 1.2f, 1.3f, 1.4f, 1.5f, 1.6f, 1.7f, 1.8f}, torch::kFloat32).reshape({2, 1, 4});
    auto output_token_probs_2 =
        torch::tensor({2.1f, 2.2f, 2.3f, 2.4f, 2.5f, 2.6f, 2.7f, 2.8f}, torch::kFloat32).reshape({2, 1, 4});

    auto draft_token_ids_t = torch::tensor({2, 0, 1, 2, 3, 1, 2, 3}, torch::kInt32).reshape({2, 4});

    auto stream_groups = StreamGroups({stream1, stream2});
    auto processor     = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    torch::Tensor              draft_token_probs_d_t;
    torch::Tensor              draft_token_ids_d_t = draft_token_ids_t;
    torch::Tensor              spec_token_ids_d_t;
    std::vector<torch::Tensor> draft_token_probs_list;
    SamplerOutput              sampler_output;

    draft_token_probs_list.push_back(output_token_probs_1);
    draft_token_probs_list.push_back(output_token_probs_2);

    processor.updateMultiStepDraftSamplerOutput(stream_groups,
                                                sampler_output,
                                                draft_token_ids_d_t,
                                                spec_token_ids_d_t,
                                                draft_token_probs_d_t,
                                                draft_token_probs_list);

    vector<int> expect_token_ids = {0, 1, 2, 1, 2, 3};
    EXPECT_EQ(expect_token_ids, toVec<int>(sampler_output.token_ids));

    vector<float> expect_all_probs = {0.1, 0.2, 0.3, 0.4, 1.1, 1.2, 1.3, 1.4, 2.1, 2.2, 2.3, 2.4,
                                      0.5, 0.6, 0.7, 0.8, 1.5, 1.6, 1.7, 1.8, 2.5, 2.6, 2.7, 2.8};
    EXPECT_EQ(expect_all_probs, toVec<float>(sampler_output.all_probs));
}

TEST_F(MtpBatchStreamProcessorTest, testUpdateOneStepAndMultiStepDraftSamplerOutputPointMass) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 1;

    auto kv_cache_config = test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                          /*block_num=*/10,
                                                          /*tokens_per_block=*/2,
                                                          rtp_llm::TYPE_INT8,
                                                          /*local_head_num_kv=*/128,
                                                          /*size_per_head=*/256);
    auto cache_manager   = std::make_shared<KVCacheManager>(kv_cache_config,
                                                          /*warmup=*/false,
                                                          /*metrics_reporter=*/nullptr,
                                                          KVCacheConfig{},
                                                          ParallelismConfig{},
                                                          runtime_config);
    ASSERT_TRUE(cache_manager->init());
    ResourceContext resource_context;
    resource_context.cache_manager = cache_manager;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    // Leave all_probs undefined (decode role point-mass path).
    stream1->getSPOutputBuffer()->tokens = torch::tensor({1, 2}, torch::kInt32).reshape({1, 2});
    stream2->getSPOutputBuffer()->tokens = torch::tensor({2, 3}, torch::kInt32).reshape({1, 2});

    auto          stream_groups = StreamGroups({stream1, stream2});
    auto          one_step_proc = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    torch::Tensor draft_token_probs_d_t;
    SamplerOutput one_step_out;
    TensorHolder  holder;
    one_step_proc.updateOneStepDraftSamplerOutput(stream_groups, one_step_out, draft_token_probs_d_t, holder);
    EXPECT_TRUE(one_step_out.token_ids_are_point_mass);
    EXPECT_FALSE(one_step_out.all_probs.defined());
    EXPECT_FALSE(draft_token_probs_d_t.defined());
    EXPECT_EQ((std::vector<int>{2, 3}), toVec<int>(one_step_out.token_ids));

    sp_config.gen_num_per_cycle = 3;
    auto multi_step_proc        = MtpBatchStreamProcessor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    auto                       draft_token_ids_t = torch::tensor({2, 0, 1, 2, 3, 1, 2, 3}, torch::kInt32).reshape({2, 4});
    torch::Tensor              spec_token_ids_d_t;
    std::vector<torch::Tensor> empty_probs_list;
    SamplerOutput              multi_step_out;
    multi_step_proc.updateMultiStepDraftSamplerOutput(
        stream_groups, multi_step_out, draft_token_ids_t, spec_token_ids_d_t, draft_token_probs_d_t, empty_probs_list);
    EXPECT_TRUE(multi_step_out.token_ids_are_point_mass);
    EXPECT_FALSE(multi_step_out.all_probs.defined());
    EXPECT_FALSE(draft_token_probs_d_t.defined());
    EXPECT_EQ((std::vector<int>{0, 1, 2, 1, 2, 3}), toVec<int>(multi_step_out.token_ids));
}

TEST_F(MtpBatchStreamProcessorTest, testPrefillDispatchUsesDraftLastHiddenOverride) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 4;

    ResourceContext resource_context;

    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {2}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {1, 2}, 2);

    std::list<GenerateStreamPtr> streams;
    streams.emplace_back(stream1);
    streams.emplace_back(stream2);

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    StreamGroups stream_groups(streams);

    MergedOutput target_output;
    target_output.sampler_output.token_ids = torch::tensor({2, -1, 1, 1, 2, 3}, torch::kInt32).reshape({2, 3});

    MergedOutput draft_output;
    draft_output.model_output.all_hidden_states =
        torch::tensor({0.3f, 0.4f, 1.5f, 1.6f, 1.7f, 1.8f}, torch::kFloat32).reshape({3, 2});
    draft_output.sampler_output.token_ids = torch::tensor({2L, 0L}, torch::kInt64).reshape({2, 1});
    draft_output.sampler_output.all_probs =
        torch::tensor({0.2f, 0.1f, 0.3f, 0.5f, 0.3f, 0.1f, 0.4f, 0.2f}, torch::kFloat32).reshape({2, 4});
    auto draft_last_hidden_states = torch::tensor({9.1f, 9.2f, 8.1f, 8.2f}, torch::kFloat32).reshape({2, 2});

    auto status = processor.dispatchPrefill(stream_groups, target_output, draft_output, draft_last_hidden_states);
    EXPECT_TRUE(status.ok());

    checkOutput(stream1, {2, 1}, {1, 2}, {0.2, 0.1, 0.3, 0.5}, {9.1, 9.2});
    checkOutput(stream2, {1, 2, 3}, {3, 0}, {0.3, 0.1, 0.4, 0.2}, {8.1, 8.2});
}

TEST_F(MtpBatchStreamProcessorTest, testDSparkCommitOnlyPrefillDispatch) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    model_config.max_seq_len                 = 2048;
    model_config.vocab_size                  = 8;
    model_config.num_layers                  = 1;
    sp_config.type                           = SP_TYPE_DSPARK;
    sp_config.gen_num_per_cycle              = 3;
    sp_config.sp_dspark_mask_token_id        = 0;

    ResourceContext resource_context;
    auto            stream = createContextStream(model_config, runtime_config, resource_context, {2}, 1);
    stream->getSPOutputBuffer()->propose_tokens_gpu = torch::tensor({9}, torch::kInt32).to(torch::kCUDA);
    StreamGroups            stream_groups({stream});
    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    MergedOutput target_output;
    target_output.sampler_output.token_ids = torch::tensor({3}, torch::kInt32).reshape({1, 1});
    MergedOutput commit_output;

    auto status = processor.dispatchPrefill(stream_groups, target_output, commit_output);
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ((std::vector<int>{2, 3}), stream->getCompleteTokenIds()->completeTokenIdsVec(0));
    EXPECT_TRUE(stream->getProposeToken().empty());
    EXPECT_FALSE(stream->getSPOutputBuffer()->all_probs.defined());
    EXPECT_FALSE(stream->getSPOutputBuffer()->hidden_states.defined());
    EXPECT_FALSE(stream->getSPOutputBuffer()->propose_tokens_gpu.defined());
}

TEST_F(MtpBatchStreamProcessorTest, ReplaySnapshotsDoNotRequirePerProposalPages) {
    // Replay/FULL tables contain canonical pages only. A legacy permutation
    // would gather proposal slot 7 from this one-page table even if no group
    // subsequently used the permutation.
    auto table = torch::tensor({11, 21}, torch::kInt32).reshape({2, 1, 1}).to(torch::kCUDA);
    auto actual =
        MtpBatchStreamProcessor::advanceLinearCacheBlockTable(table,
                                                              torch::tensor({2}, torch::kInt32).to(torch::kCUDA),
                                                              torch::tensor({8}, torch::kInt32).to(torch::kCUDA),
                                                              {CacheGroupType::FULL, CacheGroupType::FULL},
                                                              /*group_spans=*/{0, 0});
    EXPECT_TRUE(torch::equal(actual.cpu(), table.cpu()));
    EXPECT_NE(actual.data_ptr(), table.data_ptr());
}

TEST_F(MtpBatchStreamProcessorTest, testAdvanceLinearCacheBlockTableMatchesHostCommitSemantics) {
    const std::vector<int32_t> previous_lengths = {1, 63, 64, 65, 127, 128, 129, 191};
    const std::vector<int32_t> accept_lengths   = {1, 2, 3, 4, 5, 6, 7, 8};
    constexpr int64_t          group_count      = 3;
    constexpr int64_t          block_count      = 12;
    const int64_t              batch_size       = static_cast<int64_t>(previous_lengths.size());

    auto current = torch::arange(group_count * batch_size * block_count, torch::kInt32)
                       .reshape({group_count, batch_size, block_count});
    auto actual = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                      current.to(torch::kCUDA),
                      torch::tensor(previous_lengths, torch::kInt32).to(torch::kCUDA),
                      torch::tensor(accept_lengths, torch::kInt32).to(torch::kCUDA),
                      {CacheGroupType::LINEAR, CacheGroupType::FULL, CacheGroupType::LINEAR},
                      /*seq_size_per_block=*/64)
                      .cpu();

    auto expected = current.clone();
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        const int accept = accept_lengths[static_cast<size_t>(batch)];
        if (accept <= 1) {
            continue;
        }
        const int  current_cached = previous_lengths[static_cast<size_t>(batch)] - 1;
        const int  next_cached    = current_cached + accept;
        const auto cached_swap    = getCachedTokenBlockSwapIdx(current_cached, next_cached, 64);
        const auto final_swap     = getFinalTokenBlockSwapIdx(current_cached, next_cached, 64);
        for (const int64_t group : {0L, 2L}) {
            auto* row = expected.select(0, group).select(0, batch).data_ptr<int32_t>();
            std::swap(row[cached_swap.first], row[cached_swap.second]);
            std::swap(row[final_swap.first], row[final_swap.second]);
        }
    }

    EXPECT_TRUE(torch::equal(actual, expected));
    EXPECT_TRUE(torch::equal(actual.select(0, 1), current.select(0, 1)));
}

TEST_F(MtpBatchStreamProcessorTest, testAdvanceLinearCacheBlockTableMatchesEveryBlockOffsetAndAcceptLength) {
    constexpr int32_t    block_size  = 64;
    constexpr int32_t    max_accept  = 8;
    constexpr int64_t    group_count = 2;
    constexpr int64_t    block_count = 16;
    constexpr int64_t    offsets     = block_size;
    constexpr int64_t    batch_size  = offsets * max_accept;
    std::vector<int32_t> previous_lengths;
    std::vector<int32_t> accept_lengths;
    previous_lengths.reserve(batch_size);
    accept_lengths.reserve(batch_size);
    for (int32_t offset = 0; offset < block_size; ++offset) {
        for (int32_t accept = 1; accept <= max_accept; ++accept) {
            // previous_length - 1 covers every cached-token offset in a block.
            previous_lengths.push_back(block_size + offset + 1);
            accept_lengths.push_back(accept);
        }
    }

    auto current = torch::arange(group_count * batch_size * block_count, torch::kInt32)
                       .reshape({group_count, batch_size, block_count});
    auto actual = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                      current.to(torch::kCUDA),
                      torch::tensor(previous_lengths, torch::kInt32).to(torch::kCUDA),
                      torch::tensor(accept_lengths, torch::kInt32).to(torch::kCUDA),
                      {CacheGroupType::LINEAR, CacheGroupType::FULL},
                      block_size)
                      .cpu();

    auto expected = current.clone();
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        const int accept = accept_lengths[static_cast<size_t>(batch)];
        if (accept <= 1) {
            continue;
        }
        const int  current_cached = previous_lengths[static_cast<size_t>(batch)] - 1;
        const int  next_cached    = current_cached + accept;
        const auto cached_swap    = getCachedTokenBlockSwapIdx(current_cached, next_cached, block_size);
        const auto final_swap     = getFinalTokenBlockSwapIdx(current_cached, next_cached, block_size);
        auto*      row            = expected.select(0, 0).select(0, batch).data_ptr<int32_t>();
        std::swap(row[cached_swap.first], row[cached_swap.second]);
        std::swap(row[final_swap.first], row[final_swap.second]);
    }

    EXPECT_TRUE(torch::equal(actual, expected));
}

TEST_F(MtpBatchStreamProcessorTest, testSparseLinearSnapshotCommitsAcceptedStateAcrossEveryBlockBoundary) {
    constexpr int32_t block_size  = 64;
    constexpr int32_t verify_size = 8;
    constexpr int64_t group_count = 3;
    constexpr int64_t block_count = 16;
    constexpr int64_t batch_size  = block_size * verify_size;
    constexpr int32_t first_write = block_count - verify_size;
    constexpr int32_t first_tail  = first_write - 2;
    constexpr int32_t null_block  = -1;

    auto                 current = torch::full({group_count, batch_size, block_count}, null_block, torch::kInt32);
    std::vector<int32_t> previous_lengths;
    std::vector<int32_t> accept_lengths;
    // A physical state's payload is represented by the number of tokens it
    // incorporates. This checks the decode contract independently of the
    // host/GPU swap-index helpers, including rejected speculative states.
    std::vector<int32_t> state_tokens(group_count * batch_size * block_count + 1, -1);
    previous_lengths.reserve(batch_size);
    accept_lengths.reserve(batch_size);
    for (int32_t offset = 0; offset < block_size; ++offset) {
        for (int32_t accept = 1; accept <= verify_size; ++accept) {
            const int64_t batch  = offset * verify_size + accept - 1;
            const int32_t cached = first_write * block_size + offset;
            previous_lengths.push_back(cached + 1);
            accept_lengths.push_back(accept);
            for (int64_t group = 0; group < group_count; ++group) {
                auto*         row   = current.select(0, group).select(0, batch).data_ptr<int32_t>();
                const int32_t begin = group == 1 ? 0 : first_tail;
                for (int32_t slot = begin; slot < block_count; ++slot) {
                    row[slot] = static_cast<int32_t>((group * batch_size + batch) * block_count + slot + 1);
                    state_tokens[row[slot]] = (slot + 1) * block_size;
                }
                if (group == 1) {
                    continue;
                }
                // The current recurrent state may live in the previous block
                // at an exact 64-token boundary. Verify writes one state per
                // token, starting at the current block, never in old history.
                const int32_t read_slot = (cached - 1) / block_size;
                ASSERT_GT(row[read_slot], 0);
                state_tokens[row[read_slot]] = cached;
                for (int32_t token = 0; token < verify_size; ++token) {
                    ASSERT_GT(row[first_write + token], 0);
                    state_tokens[row[first_write + token]] = cached + token + 1;
                }
            }
        }
    }

    auto device_current = current.to(torch::kCUDA);
    auto actual         = MtpBatchStreamProcessor::advanceLinearCacheBlockTable(
                      device_current,
                      torch::tensor(previous_lengths, torch::kInt32).to(torch::kCUDA),
                      torch::tensor(accept_lengths, torch::kInt32).to(torch::kCUDA),
                      {CacheGroupType::LINEAR, CacheGroupType::FULL, CacheGroupType::LINEAR},
                      block_size)
                      .cpu();

    EXPECT_TRUE(torch::equal(device_current.cpu(), current));
    EXPECT_TRUE(torch::equal(actual.select(0, 1), current.select(0, 1)));
    for (int64_t batch = 0; batch < batch_size; ++batch) {
        const int32_t cached      = previous_lengths[batch] - 1;
        const int32_t accept      = accept_lengths[batch];
        const int32_t next_cached = cached + accept;
        SCOPED_TRACE(::testing::Message() << "cached=" << cached << " accept=" << accept);
        for (const int64_t group : {0L, 2L}) {
            const auto*   row       = actual.select(0, group).select(0, batch).data_ptr<int32_t>();
            const int32_t next_read = (next_cached - 1) / block_size;
            ASSERT_GT(row[next_read], 0);
            EXPECT_EQ(state_tokens[row[next_read]], next_cached);
            // Every completed boundary reached in this round must still be a
            // valid prefix checkpoint, even when a later candidate is rejected.
            const int32_t boundary = (cached / block_size + 1) * block_size;
            if (boundary <= next_cached) {
                const int32_t checkpoint = boundary / block_size - 1;
                ASSERT_GT(row[checkpoint], 0);
                EXPECT_EQ(state_tokens[row[checkpoint]], boundary);
            }
            if (cached % block_size == 0) {
                const int32_t checkpoint = cached / block_size - 1;
                ASSERT_GT(row[checkpoint], 0);
                EXPECT_EQ(state_tokens[row[checkpoint]], cached);
            }
            for (int32_t slot = 0; slot < first_tail; ++slot) {
                EXPECT_EQ(row[slot], null_block);
            }
            for (int32_t slot = first_tail; slot < block_count; ++slot) {
                EXPECT_GT(row[slot], 0);
            }
            if (accept == 1) {
                EXPECT_TRUE(
                    torch::equal(actual.select(0, group).select(0, batch), current.select(0, group).select(0, batch)));
            }
        }
    }
}

TEST_F(MtpBatchStreamProcessorTest, testSparseSnapshotOverlayDoesNotResurrectHostHistory) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    model_config.max_seq_len                 = 2048;
    model_config.vocab_size                  = 8;
    model_config.num_layers                  = 1;
    sp_config.gen_num_per_cycle              = 7;

    ResourceContext resource_context;
    auto            steady = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    auto            fresh  = createContextStream(model_config, runtime_config, resource_context, {2}, 2);
    steady->setIsContextStream(false);
    fresh->setIsContextStream(false);

    constexpr int64_t block_count = 16;
    constexpr int64_t first_tail  = 6;
    auto              physical    = torch::arange(1, block_count + 1, torch::kInt32).reshape({1, 1, block_count});
    auto              kernel      = physical + 100;
    physical.narrow(2, 0, first_tail).fill_(-1);
    kernel.narrow(2, 0, first_tail).fill_(-1);
    GenerateStream::MtpAsyncDeviceState state;
    state.next_kv_cache_block_id_gpu        = physical.to(torch::kCUDA);
    state.next_kv_cache_kernel_block_id_gpu = kernel.to(torch::kCUDA);
    steady->setMtpAsyncDeviceState(std::move(state));

    GptModelInputs model_input;
    const auto     pinned_i32 = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    // The host view intentionally disagrees with the committed device snapshot.
    model_input.kv_cache_block_id        = torch::full({1, 2, block_count}, 71, pinned_i32);
    model_input.kv_cache_kernel_block_id = torch::full({1, 2, block_count}, 171, pinned_i32);
    const auto fresh_physical            = model_input.kv_cache_block_id.select(1, 1).clone();
    const auto fresh_kernel              = model_input.kv_cache_kernel_block_id.select(1, 1).clone();

    TestableMtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    processor.overlayMtpCacheSnapshots(StreamGroups({steady, fresh}), model_input, holder);
    // The asynchronous overlay owns its source tensors even after a later
    // allocator boundary invalidates the stream's published snapshot.
    steady->clearMtpCacheSnapshot();

    EXPECT_FALSE(steady->hasMtpCacheSnapshot());
    EXPECT_TRUE(torch::equal(model_input.kv_cache_block_id.select(1, 0).cpu(), physical.select(1, 0)));
    EXPECT_TRUE(torch::equal(model_input.kv_cache_kernel_block_id.select(1, 0).cpu(), kernel.select(1, 0)));
    EXPECT_TRUE(torch::equal(model_input.kv_cache_block_id.select(1, 1).cpu(), fresh_physical));
    EXPECT_TRUE(torch::equal(model_input.kv_cache_kernel_block_id.select(1, 1).cpu(), fresh_kernel));
}

TEST_F(MtpBatchStreamProcessorTest, testCacheSnapshotOverlayKeepsPhysicalKernelPairAndFreshRows) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    model_config.max_seq_len                 = 2048;
    model_config.vocab_size                  = 8;
    model_config.num_layers                  = 1;
    sp_config.gen_num_per_cycle              = 3;

    ResourceContext resource_context;
    auto            steady = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    auto            fresh  = createContextStream(model_config, runtime_config, resource_context, {2}, 2);
    steady->setIsContextStream(false);
    fresh->setIsContextStream(false);

    const auto                          cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GenerateStream::MtpAsyncDeviceState state;
    state.next_kv_cache_block_id_gpu = torch::tensor({11, 12, 13}, torch::kInt32).reshape({1, 1, 3}).to(cuda_i32);
    state.next_kv_cache_kernel_block_id_gpu =
        torch::tensor({101, 102, 103, 104}, torch::kInt32).reshape({1, 1, 4}).to(cuda_i32);
    steady->setMtpAsyncDeviceState(std::move(state));

    GptModelInputs model_input;
    auto           pinned_i32            = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    model_input.kv_cache_block_id        = torch::zeros({1, 2, 5}, pinned_i32);
    model_input.kv_cache_kernel_block_id = torch::zeros({1, 2, 7}, pinned_i32);
    model_input.kv_cache_block_id.select(1, 1).copy_(torch::tensor({21, 22, 23, 24, 25}, torch::kInt32));
    model_input.kv_cache_kernel_block_id.select(1, 1).copy_(
        torch::tensor({201, 202, 203, 204, 205, 206, 207}, torch::kInt32));

    TestableMtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    processor.overlayMtpCacheSnapshots(StreamGroups({steady, fresh}), model_input, holder);

    ASSERT_TRUE(model_input.kv_cache_block_id.is_cuda());
    ASSERT_TRUE(model_input.kv_cache_kernel_block_id.is_cuda());
    EXPECT_EQ((std::vector<int32_t>{11, 12, 13, 0, 0}), toVec<int32_t>(model_input.kv_cache_block_id.select(1, 0)));
    EXPECT_EQ((std::vector<int32_t>{21, 22, 23, 24, 25}), toVec<int32_t>(model_input.kv_cache_block_id.select(1, 1)));
    EXPECT_EQ((std::vector<int32_t>{101, 102, 103, 104, 0, 0, 0}),
              toVec<int32_t>(model_input.kv_cache_kernel_block_id.select(1, 0)));
    EXPECT_EQ((std::vector<int32_t>{201, 202, 203, 204, 205, 206, 207}),
              toVec<int32_t>(model_input.kv_cache_kernel_block_id.select(1, 1)));

    auto too_narrow              = model_input;
    too_narrow.kv_cache_block_id = torch::zeros({1, 2, 2}, pinned_i32);
    EXPECT_ANY_THROW(processor.overlayMtpCacheSnapshots(StreamGroups({steady, fresh}), too_narrow, holder));
    too_narrow                          = model_input;
    too_narrow.kv_cache_kernel_block_id = torch::zeros({1, 2, 3}, pinned_i32);
    EXPECT_ANY_THROW(processor.overlayMtpCacheSnapshots(StreamGroups({steady, fresh}), too_narrow, holder));
}

TEST_F(MtpBatchStreamProcessorTest, testCacheSnapshotOverlayRestoresReplayPagesInMixedGroups) {
    ModelConfig model_config;
    model_config.max_seq_len = 2048;
    model_config.vocab_size  = 8;
    model_config.num_layers  = 2;
    RuntimeConfig              runtime_config;
    SpeculativeExecutionConfig sp_config;
    sp_config.gen_num_per_cycle = 3;
    CacheConfig cache_config;
    cache_config.layer_num = model_config.num_layers;
    cache_config.fromGroupedSpecs(
        {test::makeLinearSpec("linear", 1, TYPE_FP16, 1, 1), test::makeMhaSpec("full", 1, TYPE_FP16, 1, 1)},
        {{0}, {1}},
        {CacheGroupType::LINEAR, CacheGroupType::FULL},
        {"linear", "full"});
    cache_config.linear_replay.group_ids = {0};
    TestableMtpBatchStreamProcessor processor(model_config, {}, {}, cache_config, sp_config, false);

    auto steady = createContextStream(model_config, runtime_config, {}, {1}, 1);
    auto fresh  = createContextStream(model_config, runtime_config, {}, {2}, 2);
    steady->setIsContextStream(false);
    fresh->setIsContextStream(false);
    const auto                          cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    GenerateStream::MtpAsyncDeviceState state;
    state.next_kv_cache_block_id_gpu =
        torch::tensor({11, 12, 13, 31, 32, 33}, torch::kInt32).reshape({2, 1, 3}).to(cuda_i32);
    state.next_kv_cache_kernel_block_id_gpu =
        torch::tensor({101, 102, 103, 104, 301, 302, 303, 304}, torch::kInt32).reshape({2, 1, 4}).to(cuda_i32);
    steady->setMtpAsyncDeviceState(state);
    // The steady row is owned by the immutable GPU snapshot, even if its
    // mutable host resource is unavailable while bookkeeping runs.
    steady->setKVCache(BatchKVCacheResource{});

    const auto expected_physical =
        torch::tensor({11, 12, 13, 0, 0, 21, 22, 23, 24, 25, 31, 32, 33, 0, 0, 41, 42, 43, 44, 45}, torch::kInt32)
            .reshape({2, 2, 5});
    const auto expected_kernel = torch::tensor({101, 102, 103, 104, 0, 0, 0, 201, 202, 203, 204, 205, 206, 207,
                                                301, 302, 303, 304, 0, 0, 0, 401, 402, 403, 404, 405, 406, 407},
                                               torch::kInt32)
                                     .reshape({2, 2, 7});
    for (bool device_tables : {false, true}) {
        SCOPED_TRACE(device_tables);
        GptModelInputs inputs;
        inputs.kv_cache_block_id        = expected_physical.pin_memory();
        inputs.kv_cache_kernel_block_id = expected_kernel.pin_memory();
        // This is the gather contract for snapshot-backed streams: both
        // tables are zero until overlay, for every cache group.
        inputs.kv_cache_block_id.select(1, 0).zero_();
        inputs.kv_cache_kernel_block_id.select(1, 0).zero_();
        if (device_tables) {
            inputs.kv_cache_block_id        = inputs.kv_cache_block_id.to(cuda_i32);
            inputs.kv_cache_kernel_block_id = inputs.kv_cache_kernel_block_id.to(cuda_i32);
        }
        TensorHolder holder;
        processor.overlayMtpCacheSnapshots(StreamGroups({steady, fresh}), inputs, holder);
        EXPECT_TRUE(torch::equal(inputs.kv_cache_block_id.cpu(), expected_physical));
        EXPECT_TRUE(torch::equal(inputs.kv_cache_kernel_block_id.cpu(), expected_kernel));
        EXPECT_TRUE(
            torch::equal(state.next_kv_cache_block_id_gpu.cpu(), expected_physical.narrow(1, 0, 1).narrow(2, 0, 3)));
        EXPECT_TRUE(torch::equal(state.next_kv_cache_kernel_block_id_gpu.cpu(),
                                 expected_kernel.narrow(1, 0, 1).narrow(2, 0, 4)));
    }
}

TEST_F(MtpBatchStreamProcessorTest, testCacheSnapshotOverlayStridedWithoutCopy) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    model_config.max_seq_len                 = 2048;
    model_config.vocab_size                  = 8;
    model_config.num_layers                  = 1;
    sp_config.gen_num_per_cycle              = 3;

    ResourceContext resource_context;
    auto            s0 = createContextStream(model_config, runtime_config, resource_context, {1}, 1);
    auto            s1 = createContextStream(model_config, runtime_config, resource_context, {2}, 2);
    s0->setIsContextStream(false);
    s1->setIsContextStream(false);

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    // Construct [G=2, prev_B=3, W] physical and kernel backing tables, then narrow dim=1
    // so both views are non-contiguous while inner dim stride(2) == 1.
    auto backing_p = torch::arange(2 * 3 * 4, cuda_i32).reshape({2, 3, 4}) + 100;
    auto backing_k = torch::arange(2 * 3 * 5, cuda_i32).reshape({2, 3, 5}) + 500;
    auto p_slice0  = backing_p.narrow(1, 1, 1);
    auto k_slice0  = backing_k.narrow(1, 1, 1);
    auto p_slice1  = backing_p.narrow(1, 2, 1);
    auto k_slice1  = backing_k.narrow(1, 2, 1);
    ASSERT_FALSE(p_slice0.is_contiguous());
    ASSERT_FALSE(k_slice0.is_contiguous());
    ASSERT_EQ(p_slice0.stride(2), 1);
    ASSERT_EQ(k_slice0.stride(2), 1);

    GenerateStream::MtpAsyncDeviceState state0;
    state0.next_kv_cache_block_id_gpu        = p_slice0;
    state0.next_kv_cache_kernel_block_id_gpu = k_slice0;
    s0->setMtpAsyncDeviceState(std::move(state0));

    GenerateStream::MtpAsyncDeviceState state1;
    state1.next_kv_cache_block_id_gpu        = p_slice1;
    state1.next_kv_cache_kernel_block_id_gpu = k_slice1;
    s1->setMtpAsyncDeviceState(std::move(state1));

    GptModelInputs model_input;
    auto           pinned_i32            = torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true);
    model_input.kv_cache_block_id        = torch::zeros({2, 2, 6}, pinned_i32);
    model_input.kv_cache_kernel_block_id = torch::zeros({2, 2, 7}, pinned_i32);

    TestableMtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    TensorHolder holder;
    processor.overlayMtpCacheSnapshots(StreamGroups({s0, s1}), model_input, holder);

    // Group 0: row 1 of backing_p = [104..107], row 2 = [108..111], padded with 0 to width 6.
    EXPECT_EQ((std::vector<int32_t>{104, 105, 106, 107, 0, 0}),
              toVec<int32_t>(model_input.kv_cache_block_id[0][0]));
    EXPECT_EQ((std::vector<int32_t>{108, 109, 110, 111, 0, 0}),
              toVec<int32_t>(model_input.kv_cache_block_id[0][1]));
    // Group 1: row 1 of backing_p = [116..119], row 2 = [120..123].
    EXPECT_EQ((std::vector<int32_t>{116, 117, 118, 119, 0, 0}),
              toVec<int32_t>(model_input.kv_cache_block_id[1][0]));
    EXPECT_EQ((std::vector<int32_t>{120, 121, 122, 123, 0, 0}),
              toVec<int32_t>(model_input.kv_cache_block_id[1][1]));
    // Group 1 kernel: row 1 of backing_k = [520..524], row 2 = [525..529], padded to width 7.
    EXPECT_EQ((std::vector<int32_t>{520, 521, 522, 523, 524, 0, 0}),
              toVec<int32_t>(model_input.kv_cache_kernel_block_id[1][0]));
    EXPECT_EQ((std::vector<int32_t>{525, 526, 527, 528, 529, 0, 0}),
              toVec<int32_t>(model_input.kv_cache_kernel_block_id[1][1]));
}
TEST_F(MtpBatchStreamProcessorTest, testPrefillShiftsMultimodalMaskAndPackedLocations) {
    ModelConfig model_config;
    model_config.max_seq_len = 2048;
    model_config.vocab_size  = 64;
    model_config.num_layers  = 1;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;
    auto            stream1 = createContextStream(model_config, runtime_config, resource_context, {10, 11, 12}, 1);
    auto            stream2 = createContextStream(model_config, runtime_config, resource_context, {20, 21}, 2);
    auto            groups  = StreamGroups({stream1, stream2});
    SpeculativeExecutionConfig speculative;
    speculative.gen_num_per_cycle = 1;
    MtpBatchStreamProcessor processor(
        model_config, PDSepConfig{}, ProfilingDebugLoggingConfig{}, makeProcessorCacheConfig(), speculative, false);
    for (bool starts_at_boundary : {false, true}) {
        GptModelInputs input;
        input.combo_tokens          = torch::tensor({10, 11, 12, 20, 21}, torch::kInt32);
        input.input_lengths         = torch::tensor({3, 2}, torch::kInt32);
        input.text_tokens_mask      = torch::tensor({1, 0, 1, 1, 0}, torch::kInt32);
        input.combo_tokens_type_ids = torch::tensor({0, 1, 0, 0, 1}, torch::kInt32);
        input.mm_features_locs =
            torch::tensor(starts_at_boundary ? std::vector<int>{0, 3} : std::vector<int>{1, 4}, torch::kInt32);
        int rows                  = starts_at_boundary ? 2 : 1;
        input.multimodal_features = std::vector<torch::Tensor>{torch::ones({rows, 4}), torch::ones({rows, 4})};
        input.mm_extra_input      = std::vector<torch::Tensor>{torch::arange(rows * 8), torch::arange(rows * 8)};
        GptModelOutputs output;
        SamplerOutput   sampled;
        sampled.token_ids = torch::tensor({{30}, {40}}, torch::kInt32);
        TensorHolder holder;
        processor.updatePrefillPostDraftModelInput(groups, input, output, sampled, holder);
        EXPECT_EQ((std::vector<int>{11, 12, 30, 21, 40}), toVec<int>(input.combo_tokens));
        EXPECT_EQ((std::vector<int>{0, 1, 1, 0, 1}), toVec<int>(input.text_tokens_mask));
        EXPECT_EQ((std::vector<int>{1, 0, 0, 1, 0}), toVec<int>(input.combo_tokens_type_ids));
        EXPECT_EQ((std::vector<int>{0, 3}), toVec<int>(input.mm_features_locs));
        ASSERT_EQ(input.multimodal_features->size(), 2);
        EXPECT_EQ(input.multimodal_features->at(0).size(0), 1);
        EXPECT_EQ(input.multimodal_features->at(1).size(0), 1);
        EXPECT_EQ(input.mm_extra_input->at(0).numel(), 8);
        EXPECT_EQ(input.mm_extra_input->at(1).numel(), 8);
    }
}

TEST_F(MtpBatchStreamProcessorTest, testGatherSpecSamplerInputCompactTokenIdsSkipsHistoryWhenPenaltiesInactive) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len    = 2048;
    model_config.vocab_size     = 4;
    model_config.num_layers     = 1;
    sp_config.gen_num_per_cycle = 3;
    sp_config.type              = SP_TYPE_EAGLE;

    ResourceContext   resource_context;
    GenerateStreamPtr stream1 = createContextStream(model_config, runtime_config, resource_context, {5}, 1);
    GenerateStreamPtr stream2 = createContextStream(model_config, runtime_config, resource_context, {6, 7}, 2);
    stream1->setScoreLen(sp_config.gen_num_per_cycle + 1);
    stream2->setScoreLen(sp_config.gen_num_per_cycle + 1);

    StreamGroups            stream_groups({stream1, stream2});
    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    GptModelOutputs model_output;
    model_output.logits = torch::randn({8, 4}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto draft_token_ids = torch::tensor({1, 2, 3, 3, 2, 1}, torch::kInt32).reshape({2, 3});

    auto compact_status = processor.gatherSpecSamplerInput(
        stream_groups, model_output, {}, draft_token_ids, /*allow_compact_token_ids=*/true);
    ASSERT_TRUE(compact_status.ok());
    const auto& compact = compact_status.value();
    EXPECT_TRUE(compact.token_ids.is_cuda());
    EXPECT_EQ((std::vector<int64_t>{8, 2}), compact.token_ids.sizes().vec());
    EXPECT_EQ(compact.logits.data_ptr(), model_output.logits.data_ptr());

    stream1->generateConfig()->repetition_penalty = 1.2f;
    auto fallback_status = processor.gatherSpecSamplerInput(
        stream_groups, model_output, {}, draft_token_ids, /*allow_compact_token_ids=*/true);
    ASSERT_TRUE(fallback_status.ok());
    const auto& fallback = fallback_status.value();
    EXPECT_TRUE(fallback.token_ids.is_cuda());
    EXPECT_EQ((std::vector<int64_t>{8, static_cast<int64_t>(fallback.step + 1)}), fallback.token_ids.sizes().vec());
    EXPECT_GT(fallback.token_ids.size(1), 2);
    EXPECT_EQ(5, fallback.token_ids[0][0].item<int32_t>());
    EXPECT_EQ(1, fallback.token_ids[0][1].item<int32_t>());
}

TEST_F(MtpBatchStreamProcessorTest, NonLinearDevicePositionsAvoidsCompletionToctou) {
    autil::EnvGuard             stream_async("RTP_LLM_STREAM_ASYNC", "0");
    autil::EnvGuard             device_state("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1");
    ModelConfig                 model_config;
    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 32;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    SpeculativeExecutionConfig sp_config;
    sp_config.gen_num_per_cycle = 3;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;

    auto steady = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3, 4}, 1);
    steady->setIsContextStream(false);
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    // Non-linear stream leaves next_kv_cache_block_id_gpu undefined (hasMtpCacheSnapshot() == false)
    // while publishing epoch > 0, propose_tokens_gpu, next_seq_len_gpu, and last_hidden_states_gpu.
    GenerateStream::MtpAsyncDeviceState steady_state;
    steady_state.propose_tokens_gpu       = torch::full({1, 1}, 11, cuda_i32);
    steady_state.next_seq_len_gpu         = torch::full({1}, 6, cuda_i32);
    steady_state.last_hidden_states_gpu   = torch::ones({1, 4}, cuda_i32.dtype(torch::kFloat16));
    steady_state.next_seq_len_upper_bound = 6;
    steady->setMtpAsyncDeviceState(std::move(steady_state));
    steady->incPendingAsyncBookkeeping();
    auto pending_guard = std::shared_ptr<void>(nullptr, [steady](void*) {
        while (steady->hasPendingAsyncBookkeeping()) {
            steady->decPendingAsyncBookkeepingAndMaybeRelease();
        }
    });

    MtpBatchStreamProcessor processor(model_config,
                                      PDSepConfig{},
                                      ProfilingDebugLoggingConfig{},
                                      makeProcessorCacheConfig(),
                                      sp_config,
                                      false);
    TensorHolder            holder;
    StreamGroups            stream_groups({steady});
    auto                    gathered = processor.gatherDecodeModelInput(stream_groups, holder);
    ASSERT_TRUE(gathered.ok()) << gathered.status().ToString();
    auto& model_input = gathered.value();
    EXPECT_TRUE(model_input.has_pending_async_bookkeeping);
    EXPECT_EQ((vector<int>{0, 0, 0}), toVec<int>(model_input.combo_position_ids));

    // Simulate async bookkeeping completing between gatherDecodeModelInput and
    // prepareDecodeDraftModelInput: device_positions must remain true via the latched flag.
    steady->decPendingAsyncBookkeepingAndMaybeRelease();
    EXPECT_FALSE(steady->hasPendingAsyncBookkeeping());
    EXPECT_FALSE(steady->hasMtpCacheSnapshot());

    processor.prepareDecodeDraftModelInput(stream_groups, model_input, holder);
    EXPECT_EQ((vector<int>{11}), toVec<int>(model_input.combo_tokens));
    EXPECT_EQ((vector<int>{5}), toVec<int>(model_input.prefix_lengths));
    EXPECT_EQ((vector<int>{5, 5, 5}), toVec<int>(model_input.combo_position_ids));
}

#if USING_CUDA
TEST_F(MtpBatchStreamProcessorTest, FusedDevicePrepareKernelsMatchReference) {
    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
    const auto cuda_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const auto cuda_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA);
    mtp_device_kernels::MtpPinnedScratchPool scratch;

    // 1. invokeMtpGatherPreviousTargetTokens (B=1 steady + B=3 mixed i32/i64/fallback/clamped)
    {
        auto tok0 = torch::tensor({{10, 20, 30}}, cuda_i32);
        auto len0 = torch::tensor({2}, cuda_i32);
        auto out1 = torch::empty({1}, cuda_i32);
        mtp_device_kernels::GatherTargetTokenRowDesc r0{tok0.data_ptr(), len0.data_ptr(), 3, 999, 0, 0, 0};
        mtp_device_kernels::invokeMtpGatherPreviousTargetTokens({r0}, out1, &scratch);
        EXPECT_EQ((std::vector<int32_t>{20}), toVec<int32_t>(out1));

        auto tok1 = torch::tensor({{40, 50, 60}}, cuda_i64);
        auto len1 = torch::tensor({10}, cuda_i64);  // clamped to last col
        mtp_device_kernels::GatherTargetTokenRowDesc r1{tok1.data_ptr(), len1.data_ptr(), 3, 999, 1, 1, 0};
        mtp_device_kernels::GatherTargetTokenRowDesc r2{nullptr, nullptr, 0, 77, 0, 0, 0};
        auto                                         out3 = torch::empty({3}, cuda_i32);
        mtp_device_kernels::invokeMtpGatherPreviousTargetTokens({r0, r1, r2}, out3, &scratch);
        EXPECT_EQ((std::vector<int32_t>{20, 60, 77}), toVec<int32_t>(out3));
    }

    // 2. invokeMtpPrepareDecodeDraftInput (B=1 scalar-arg + B=3 mixed with MRoPE offsets)
    {
        auto prop0 = torch::tensor({101}, cuda_i32);
        auto seq0  = torch::tensor({12}, cuda_i32);
        auto prop1 = torch::tensor({202}, cuda_i64);
        auto seq1  = torch::tensor({25}, cuda_i64);

        auto c_tok = torch::empty({1}, cuda_i32);
        auto s_len = torch::empty({1}, cuda_i32);
        auto p_len = torch::empty({1}, cuda_i32);
        auto i_len = torch::empty({1}, cuda_i32);
        auto lm_i  = torch::empty({1}, cuda_i32);
        auto pos   = torch::empty({3}, cuda_i32);
        mtp_device_kernels::DecodeDraftRowDesc d0{prop0.data_ptr(), seq0.data_ptr(), 0, 0, 1, 0, 0, {0, 0}};
        mtp_device_kernels::invokeMtpPrepareDecodeDraftInput(
            {d0}, 3, nullptr, c_tok, s_len, p_len, &i_len, lm_i, &pos, &scratch);
        EXPECT_EQ((std::vector<int32_t>{101}), toVec<int32_t>(c_tok));
        EXPECT_EQ((std::vector<int32_t>{11}), toVec<int32_t>(s_len));
        EXPECT_EQ((std::vector<int32_t>{11}), toVec<int32_t>(p_len));
        EXPECT_EQ((std::vector<int32_t>{1}), toVec<int32_t>(i_len));
        EXPECT_EQ((std::vector<int32_t>{0}), toVec<int32_t>(lm_i));
        EXPECT_EQ((std::vector<int32_t>{11, 11, 11}), toVec<int32_t>(pos));

        mtp_device_kernels::DecodeDraftRowDesc d1{prop1.data_ptr(), seq1.data_ptr(), 0, 0, 1, 1, 1, {0, 0}};
        mtp_device_kernels::DecodeDraftRowDesc d2{nullptr, nullptr, 303, 7, 2, 0, 0, {0, 0}};
        std::vector<int32_t>                   offsets{0, 0, 0, 4, 5, 6, -1, 0, 1};
        auto c_tok3 = torch::empty({3}, cuda_i32);
        auto s_len3 = torch::empty({3}, cuda_i32);
        auto p_len3 = torch::empty({3}, cuda_i32);
        auto i_len3 = torch::empty({3}, cuda_i32);
        auto lm_i3  = torch::empty({3}, cuda_i32);
        auto pos3   = torch::empty({9}, cuda_i32);
        mtp_device_kernels::invokeMtpPrepareDecodeDraftInput(
            {d0, d1, d2}, 3, &offsets, c_tok3, s_len3, p_len3, &i_len3, lm_i3, &pos3, &scratch);
        EXPECT_EQ((std::vector<int32_t>{101, 202, 303}), toVec<int32_t>(c_tok3));
        EXPECT_EQ((std::vector<int32_t>{11, 24, 7}), toVec<int32_t>(s_len3));
        EXPECT_EQ((std::vector<int32_t>{11, 24, 7}), toVec<int32_t>(p_len3));
        EXPECT_EQ((std::vector<int32_t>{1, 1, 2}), toVec<int32_t>(i_len3));
        EXPECT_EQ((std::vector<int32_t>{0, 1, 2}), toVec<int32_t>(lm_i3));
        EXPECT_EQ((std::vector<int32_t>{11, 11, 11, 28, 29, 30, 6, 7, 8}), toVec<int32_t>(pos3));

        // 3. invokeMtpAdvanceDraftInput (verify out-of-place advance preserves inputs)
        auto adv_seq = torch::empty_like(s_len3);
        auto adv_pos = torch::empty_like(pos3);
        mtp_device_kernels::invokeMtpAdvanceDraftInput(s_len3, pos3, adv_seq, adv_pos);
        EXPECT_EQ((std::vector<int32_t>{12, 25, 8}), toVec<int32_t>(adv_seq));
        EXPECT_EQ((std::vector<int32_t>{12, 12, 12, 29, 30, 31, 7, 8, 9}), toVec<int32_t>(adv_pos));
        EXPECT_EQ((std::vector<int32_t>{11, 24, 7}), toVec<int32_t>(s_len3));

        // 4. invokeMtpExpandPositionIdsFromStep0 & FromPrefix
        auto exp_step0 = torch::empty({3 * 2 * 3}, cuda_i32);
        mtp_device_kernels::invokeMtpExpandPositionIdsFromStep0(pos3, 3, 2, 3, exp_step0);
        EXPECT_EQ(
            (std::vector<int32_t>{11, 11, 11, 12, 12, 12, 28, 29, 30, 29, 30, 31, 6, 7, 8, 7, 8, 9}),
            toVec<int32_t>(exp_step0));

        auto exp_pref = torch::empty({3 * 2 * 3}, cuda_i32);
        mtp_device_kernels::invokeMtpExpandPositionIdsFromPrefix(s_len3, &offsets, 2, 3, exp_pref, &scratch);
        EXPECT_TRUE(torch::equal(exp_step0, exp_pref));
    }

    // 5. invokeMtpBuildFixedWidthDraftOutputIndexes
    {
        auto acc_len = torch::tensor({1, 3, 5, 2}, cuda_i64);
        auto out_idx = torch::empty({4}, cuda_i32);
        mtp_device_kernels::invokeMtpBuildFixedWidthDraftOutputIndexes(acc_len, 5, out_idx);
        EXPECT_EQ((std::vector<int32_t>{0, 7, 14, 16}), toVec<int32_t>(out_idx));
    }

    // 6. invokeMtpOverlayCacheSnapshots (single & ragged batch)
    {
        auto src0_p = torch::tensor({{{11, 12, 13}, {21, 22, 23}}}, cuda_i32).permute({1, 0, 2}).contiguous();
        auto src0_k = torch::tensor({{{31, 32, 33, 34}}}, cuda_i32);
        auto src1_p = torch::tensor({{{41, 42}, {51, 52}}}, cuda_i32).permute({1, 0, 2}).contiguous();
        auto src1_k = torch::tensor({{{61, 62}}}, cuda_i32);
        auto dst_p  = torch::full({2, 3, 4}, -1, cuda_i32);
        auto dst_k  = torch::full({1, 3, 5}, -1, cuda_i32);
        mtp_device_kernels::CacheSnapshotOverlayDesc r0{
            src0_p.data_ptr<int32_t>(), src0_k.data_ptr<int32_t>(), 0, 3, 4, 3, 4, 0};
        mtp_device_kernels::CacheSnapshotOverlayDesc r2{
            src1_p.data_ptr<int32_t>(), src1_k.data_ptr<int32_t>(), 2, 2, 2, 2, 2, 0};
        mtp_device_kernels::invokeMtpOverlayCacheSnapshots({r0, r2}, dst_p, &dst_k, &scratch);
        EXPECT_EQ((std::vector<int32_t>{11, 12, 13, 0}), toVec<int32_t>(dst_p[0][0]));
        EXPECT_EQ((std::vector<int32_t>{-1, -1, -1, -1}), toVec<int32_t>(dst_p[0][1]));
        EXPECT_EQ((std::vector<int32_t>{41, 42, 0, 0}), toVec<int32_t>(dst_p[0][2]));
        EXPECT_EQ((std::vector<int32_t>{21, 22, 23, 0}), toVec<int32_t>(dst_p[1][0]));
        EXPECT_EQ((std::vector<int32_t>{51, 52, 0, 0}), toVec<int32_t>(dst_p[1][2]));
        EXPECT_EQ((std::vector<int32_t>{31, 32, 33, 34, 0}), toVec<int32_t>(dst_k[0][0]));
        EXPECT_EQ((std::vector<int32_t>{-1, -1, -1, -1, -1}), toVec<int32_t>(dst_k[0][1]));
        EXPECT_EQ((std::vector<int32_t>{61, 62, 0, 0, 0}), toVec<int32_t>(dst_k[0][2]));
    }

    // 7. invokeMtpDispatchStateAndGatherHidden (aligned uint4 & unaligned uint8 byte paths)
    {
        auto prev0   = torch::tensor({10}, cuda_i32);
        auto acc     = torch::tensor({2, 3}, cuda_i32);
        auto hidden  = torch::arange(2 * 3 * 16, cuda_f32).reshape({6, 16});
        auto out_nxt = torch::empty({2}, cuda_i32);
        auto out_prv = torch::empty({2}, cuda_i32);
        auto out_hid = torch::empty({2, 16}, cuda_f32);
        mtp_device_kernels::DispatchStateRowDesc d0{prev0.data_ptr<int32_t>(), 0, 0};
        mtp_device_kernels::DispatchStateRowDesc d1{nullptr, 20, 0};
        mtp_device_kernels::invokeMtpDispatchStateAndGatherHidden(
            {d0, d1}, acc, hidden, 3, out_nxt, out_hid, &out_prv, &scratch);
        EXPECT_EQ((std::vector<int32_t>{12, 23}), toVec<int32_t>(out_nxt));
        EXPECT_EQ((std::vector<int32_t>{10, 20}), toVec<int32_t>(out_prv));
        EXPECT_TRUE(torch::equal(out_hid[0], hidden[1]));
        EXPECT_TRUE(torch::equal(out_hid[1], hidden[5]));

        auto hidden_u8  = torch::arange(2 * 3 * 3, cuda_u8).reshape({6, 3});
        auto out_hid_u8 = torch::empty({2, 3}, cuda_u8);
        mtp_device_kernels::invokeMtpDispatchStateAndGatherHidden(
            {d0, d1}, acc, hidden_u8, 3, out_nxt, out_hid_u8, nullptr, &scratch);
        EXPECT_TRUE(torch::equal(out_hid_u8[0], hidden_u8[1]));
        EXPECT_TRUE(torch::equal(out_hid_u8[1], hidden_u8[5]));
    }

    // 8. invokeMtpCopyPatchKvCacheSnapshots
    {
        auto src_p = torch::tensor({{{1, 2, 3}, {4, 5, 6}}, {{7, 8, 9}, {10, 11, 12}}}, cuda_i32);
        auto dst_p = torch::empty({2, 2, 5}, cuda_i32);
        auto src_k = torch::tensor({{{100, 101}, {102, 103}}}, cuda_i32);
        auto dst_k = torch::empty({1, 2, 4}, cuda_i32);
        std::vector<mtp_device_kernels::KvSnapshotPatchDesc> patches{
            {0, 0, 3, 99, 0, {0, 0, 0}},
            {1, 1, 4, 88, 0, {0, 0, 0}},
            {0, 1, 2, 777, 1, {0, 0, 0}},
        };
        mtp_device_kernels::invokeMtpCopyPatchKvCacheSnapshots(src_p, dst_p, src_k, &dst_k, patches, &scratch);
        EXPECT_EQ((std::vector<int32_t>{1, 2, 3, 99, 0}), toVec<int32_t>(dst_p[0][0]));
        EXPECT_EQ((std::vector<int32_t>{4, 5, 6, 0, 0}), toVec<int32_t>(dst_p[0][1]));
        EXPECT_EQ((std::vector<int32_t>{7, 8, 9, 0, 0}), toVec<int32_t>(dst_p[1][0]));
        EXPECT_EQ((std::vector<int32_t>{10, 11, 12, 0, 88}), toVec<int32_t>(dst_p[1][1]));
        EXPECT_EQ((std::vector<int32_t>{100, 101, 0, 0}), toVec<int32_t>(dst_k[0][0]));
        EXPECT_EQ((std::vector<int32_t>{102, 103, 777, 0}), toVec<int32_t>(dst_k[0][1]));
    }
}

TEST_F(MtpBatchStreamProcessorTest, PrepareDecodeDraftModelInputMixedBatchWithCudaFallbackProposal) {
    ModelConfig model_config;
    model_config.max_seq_len                           = 2048;
    model_config.vocab_size                            = 128;
    model_config.num_layers                            = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    SpeculativeExecutionConfig sp_config;
    sp_config.gen_num_per_cycle = 3;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;

    auto steady     = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3, 4}, 1);
    auto fresh_cuda = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3}, 1);
    auto fresh_cpu  = createContextStream(model_config, runtime_config, resource_context, {1, 2, 3}, 1);
    fresh_cuda->setIsContextStream(false);
    fresh_cpu->setIsContextStream(false);

    const auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    const auto cuda_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);

    GenerateStream::MtpAsyncDeviceState steady_state;
    steady_state.propose_tokens_gpu                = torch::full({1, 1}, 11, cuda_i32);
    steady_state.next_seq_len_gpu                  = torch::full({1}, 6, cuda_i32);
    steady_state.next_seq_len_upper_bound          = 6;
    steady_state.next_kv_cache_block_id_gpu        = torch::ones({1, 1, 1}, cuda_i32);
    steady_state.next_kv_cache_kernel_block_id_gpu = steady_state.next_kv_cache_block_id_gpu.clone();
    steady->setMtpAsyncDeviceState(std::move(steady_state));

    // Fresh stream with undefined MtpAsyncDeviceState but CUDA sp_output_buffer->propose_tokens_gpu.
    fresh_cuda->getSPOutputBuffer()->tokens             = torch::tensor({{0, 99}}, torch::kInt32);
    fresh_cuda->getSPOutputBuffer()->propose_tokens_gpu = torch::tensor({{77, 22}}, cuda_i64);

    // Fresh stream with CPU-only fallback proposal in sp_output_buffer->tokens.
    fresh_cpu->getSPOutputBuffer()->propose_tokens_gpu = torch::Tensor();
    fresh_cpu->getSPOutputBuffer()->tokens             = torch::tensor({{0, 33}}, torch::kInt32);

    MtpBatchStreamProcessor processor(model_config,
                                      PDSepConfig{},
                                      ProfilingDebugLoggingConfig{},
                                      makeProcessorCacheConfig(),
                                      sp_config,
                                      false);
    TensorHolder            holder;
    GptModelInputs          input;
    input.input_lengths      = torch::tensor({1, 1, 1}, torch::kInt32);
    input.sequence_lengths   = torch::tensor({0, 10, 20}, torch::kInt32);
    input.combo_position_ids = torch::tensor({0, 0, 0, 10, 10, 10, 20, 20, 20}, torch::kInt32);

    processor.prepareDecodeDraftModelInput(StreamGroups({steady, fresh_cuda, fresh_cpu}), input, holder);
    EXPECT_EQ((vector<int>{11, 22, 33}), toVec<int>(input.combo_tokens));
    EXPECT_EQ((vector<int>{5, 10, 20}), toVec<int>(input.sequence_lengths));
    EXPECT_EQ((vector<int>{5, 10, 20}), toVec<int>(input.prefix_lengths));
    EXPECT_EQ((vector<int>{1, 1, 1}), toVec<int>(input.input_lengths));
    EXPECT_EQ((vector<int>{0, 1, 2}), toVec<int>(input.lm_output_indexes));
    EXPECT_EQ((vector<int>{5, 5, 5, 10, 10, 10, 20, 20, 20}), toVec<int>(input.combo_position_ids));
}
#endif

TEST_F(MtpBatchStreamProcessorTest, DynamicKEffectiveProposeStepSlicesVerifyAndSpecUpdate) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();

    model_config.max_seq_len                          = 2048;
    model_config.vocab_size                           = 8;
    model_config.num_layers                           = 1;
    model_config.mm_model_config.mm_position_ids_style = MROPE;
    model_config.attn_config.rope_config.index_factor  = 3;
    sp_config.gen_num_per_cycle                        = 8;
    sp_config.type                                     = SP_TYPE_MTP;
    sp_config.dynamic_k_schedule                       = "1:8,4:4";

    ResourceContext resource_context;
    resource_context.cache_manager =
        std::make_shared<KVCacheManager>(test::makeSimpleMhaCacheConfig(/*layer_num=*/1,
                                                                        /*block_num=*/10,
                                                                        /*tokens_per_block=*/2,
                                                                        rtp_llm::TYPE_INT8,
                                                                        /*local_head_num_kv=*/128,
                                                                        /*size_per_head=*/256));
    GenerateStreamPtr stream = createContextStream(model_config, runtime_config, resource_context, {10, 11, 12}, 1);
    stream->setScoreLen(sp_config.gen_num_per_cycle + 1);
    stream->generateConfig()->do_sample          = true;
    stream->generateConfig()->repetition_penalty = 1.1f;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);
    StreamGroups stream_groups({stream});

    // 1. Non-compact gatherSpecSamplerInput with effective_propose_step=4 (< max 8) must allocate
    // and populate exactly 5 rows instead of stream->scoreLen() (9), avoiding OOB in fillSamplerCommonInputs.
    const size_t    active_k = 4;
    GptModelOutputs model_output;
    model_output.logits =
        torch::zeros({static_cast<int64_t>(active_k + 1), static_cast<int64_t>(model_config.vocab_size)},
                     torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    auto draft_token_ids = torch::tensor({{1, 2, 3, 4}}, torch::kInt32);
    auto sampler_status  = processor.gatherSpecSamplerInput(
        stream_groups, model_output, {}, draft_token_ids, /*allow_compact_token_ids=*/false, active_k);
    ASSERT_TRUE(sampler_status.ok()) << sampler_status.status().ToString();
    const auto& sampler_inputs = sampler_status.value();
    EXPECT_EQ(sampler_inputs.batch_size, active_k + 1);
    EXPECT_EQ(sampler_inputs.input_lengths.size(0), static_cast<int64_t>(active_k + 1));
    EXPECT_EQ((std::vector<int32_t>{3, 4, 5, 6, 7}), toVec<int32_t>(sampler_inputs.sequence_lengths));

    // 2. Target-verify position expansion respects effective_propose_step=4 (5 verify cols).
    GptModelInputs verify_input;
    verify_input.combo_position_ids = torch::tensor({20, 21, 22}, torch::kInt32);
    processor.expandDecodeTargetVerifyPositionIds(verify_input, /*batch_size=*/1, active_k);
    EXPECT_EQ(
        (std::vector<int32_t>{20, 21, 22, 21, 22, 23, 22, 23, 24, 23, 24, 25, 24, 25, 26}),
        toVec<int32_t>(verify_input.combo_position_ids));

    // 3. dispatchDecode at k=8 then k=4 keeps speculative_accepted_tokens_per_pos_ grow-only at size 8.
    auto sp_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buffer->tokens = torch::zeros({1, 2}, torch::kInt32);
    stream->setSPOutputBuffer(sp_buffer);
    stream->setIsContextStream(false);

    auto run_dispatch = [&](size_t k, int32_t accept_len_val) {
        speculative::SpeculativeSamplerOutput spec_out;
        spec_out.accept_len    = torch::tensor({accept_len_val}, torch::kInt32);
        spec_out.accept_tokens = torch::full({1, static_cast<int64_t>(k + 1)}, 1, torch::kInt32);
        MergedOutput draft_prefill;
        draft_prefill.model_output.all_hidden_states =
            torch::zeros({static_cast<int64_t>(accept_len_val), 2}, torch::kFloat32);
        draft_prefill.sampler_output.token_ids = torch::tensor({{5}}, torch::kInt32);
        draft_prefill.sampler_output.all_probs =
            torch::zeros({1, static_cast<int64_t>(model_config.vocab_size)}, torch::kFloat32);
        ASSERT_TRUE(processor.dispatchDecode(StreamGroups({stream}), spec_out, draft_prefill, k).ok());
    };
    run_dispatch(8, 7);  // proposes 8, accepts 6 draft tokens (positions 0..5)
    run_dispatch(4, 3);  // proposes 4, accepts 2 draft tokens (positions 0..1)
    const auto& per_pos = stream->speculativeAcceptedTokensPerPos();
    EXPECT_EQ(per_pos, (std::vector<int32_t>{2, 2, 1, 1, 1, 1, 0, 0}));
}

TEST_F(MtpBatchStreamProcessorTest, testUpdatePrefillPostDraftModelInputMultimodalChunkedMask) {
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    ResourceContext             resource_context;
    resource_context.cache_manager = std::make_shared<KVCacheManager>(cache_config);

    model_config.max_seq_len                   = 2048;
    model_config.vocab_size                    = 1024;
    model_config.num_layers                    = 1;
    model_config.mm_model_config.is_multimodal = true;
    sp_config.gen_num_per_cycle                = 1;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    auto make_mm_chunk_stream = [&](const std::vector<int32_t>&       input_ids,
                                    const std::vector<int32_t>&       mm_locs,
                                    const std::vector<int32_t>&       text_mask,
                                    const std::vector<torch::Tensor>& features,
                                    int                               chunk_size,
                                    int                               block_id) {
        auto query                 = make_shared<GenerateInput>();
        query->input_ids           = torch::tensor(input_ids, torch::kInt32);
        query->generate_config     = make_shared<GenerateConfig>();
        query->mm_locs             = torch::tensor(mm_locs, torch::kInt32);
        query->text_tokens_mask    = torch::tensor(text_mask, torch::kInt32);
        query->multimodal_features = features;
        auto stream                = make_shared<NormalGenerateStream>(
            query, model_config, runtime_config, resource_context, nullptr);

        BatchKVCacheResource addr;
        addr.resetBatchSize(1);
        addr.initGroups(cache_config.topologyPtr());
        addr.setBatchBlocks(0, "default", {block_id});
        stream->setKVCache(addr);
        stream->setChunkSize(chunk_size);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->setNeedReleaseResource(false);
        return stream;
    };

    // Case (a): pure-text middle chunk [0, 3) where an image begins right at boundary_pos=3.
    {
        auto feat   = torch::arange(6, torch::kFloat32).reshape({3, 2});
        auto stream = make_mm_chunk_stream({10, 11, 12, -1, -1, -1, 20},
                                           /*mm_locs=*/{3},
                                           /*text_mask=*/{1, 1, 1, 0, 0, 0, 1},
                                           {feat},
                                           /*chunk_size=*/3,
                                           /*block_id=*/1);
        ASSERT_TRUE(stream->isMiddleChunk());

        StreamGroups stream_groups({stream});
        TensorHolder holder;
        auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
        ASSERT_TRUE(model_input_status.ok()) << model_input_status.status().ToString();
        auto& model_input = model_input_status.value();
        ASSERT_FALSE(model_input.multimodal_features.has_value());
        EXPECT_EQ(toVec<int>(model_input.text_tokens_mask), (vector<int>{1, 1, 1}));

        GptModelOutputs model_output;
        model_output.all_hidden_states = torch::zeros({3, 2}, torch::kFloat32);
        SamplerOutput sampler_output;
        sampler_output.token_ids = torch::tensor({{99}}, torch::kInt32);

        processor.updatePrefillPostDraftModelInput(stream_groups, model_input, model_output, sampler_output, holder);
        EXPECT_EQ(toVec<int>(model_input.combo_tokens), (vector<int>{11, 12, -1}));
        EXPECT_EQ(toVec<int>(model_input.text_tokens_mask), (vector<int>{1, 1, 0}));
        EXPECT_EQ(toVec<int>(model_input.text_tokens_mask).back(), 0);
    }

    // Cases (b) and (c): middle chunk [0, 4) cutting inside an image, then final chunk [4, 8).
    {
        auto feat   = torch::arange(8, torch::kFloat32).reshape({4, 2});
        auto stream = make_mm_chunk_stream({10, 11, -1, -1, -1, -1, 20, 21},
                                           /*mm_locs=*/{2},
                                           /*text_mask=*/{1, 1, 0, 0, 0, 0, 1, 1},
                                           {feat},
                                           /*chunk_size=*/4,
                                           /*block_id=*/2);
        ASSERT_TRUE(stream->isMiddleChunk());

        // Case (b): boundary_pos=4 is still an image token -> text_tokens_mask[-1] == 0.
        {
            StreamGroups stream_groups({stream});
            TensorHolder holder;
            auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
            ASSERT_TRUE(model_input_status.ok()) << model_input_status.status().ToString();
            auto& model_input = model_input_status.value();

            GptModelOutputs model_output;
            model_output.all_hidden_states = torch::zeros({4, 2}, torch::kFloat32);
            SamplerOutput sampler_output;
            sampler_output.token_ids = torch::tensor({{99}}, torch::kInt32);

            processor.updatePrefillPostDraftModelInput(stream_groups, model_input, model_output, sampler_output, holder);
            EXPECT_EQ(toVec<int>(model_input.combo_tokens), (vector<int>{11, -1, -1, -1}));
            EXPECT_EQ(toVec<int>(model_input.text_tokens_mask), (vector<int>{1, 0, 0, 0}));
            EXPECT_EQ(toVec<int>(model_input.mm_features_locs), (vector<int>{1}));
            ASSERT_TRUE(model_input.multimodal_features.has_value());
            ASSERT_EQ(model_input.multimodal_features->size(), 1);
            EXPECT_TRUE(torch::equal(model_input.multimodal_features->at(0).cpu(), feat.slice(0, 0, 2)));
        }

        // Case (c): advance to final chunk [4, 8) -> sampled tail token gets text_tokens_mask[-1] == 1.
        stream->advanceChunk();
        ASSERT_FALSE(stream->isMiddleChunk());
        {
            StreamGroups stream_groups({stream});
            TensorHolder holder;
            auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
            ASSERT_TRUE(model_input_status.ok()) << model_input_status.status().ToString();
            auto& model_input = model_input_status.value();

            GptModelOutputs model_output;
            model_output.all_hidden_states = torch::zeros({4, 2}, torch::kFloat32);
            SamplerOutput sampler_output;
            sampler_output.token_ids = torch::tensor({{77}}, torch::kInt32);

            processor.updatePrefillPostDraftModelInput(stream_groups, model_input, model_output, sampler_output, holder);
            EXPECT_EQ(toVec<int>(model_input.combo_tokens), (vector<int>{-1, 20, 21, 77}));
            EXPECT_EQ(toVec<int>(model_input.text_tokens_mask), (vector<int>{0, 1, 1, 1}));
            EXPECT_EQ(toVec<int>(model_input.text_tokens_mask).back(), 1);
            EXPECT_EQ(toVec<int>(model_input.mm_features_locs), (vector<int>{0}));
            ASSERT_TRUE(model_input.multimodal_features.has_value());
            ASSERT_EQ(model_input.multimodal_features->size(), 1);
            EXPECT_TRUE(torch::equal(model_input.multimodal_features->at(0).cpu(), feat.slice(0, 3, 4)));
        }
    }

    // Batched per-row boundary handling: middle chunk with image boundary (row 0) + final chunk (row 1).
    {
        auto feat0   = torch::arange(6, torch::kFloat32).reshape({3, 2});
        auto stream0 = make_mm_chunk_stream({10, 11, -1, -1, -1, 20},
                                            /*mm_locs=*/{2},
                                            /*text_mask=*/{1, 1, 0, 0, 0, 1},
                                            {feat0},
                                            /*chunk_size=*/2,
                                            /*block_id=*/3);
        auto feat1   = torch::arange(4, torch::kFloat32).reshape({2, 2});
        auto stream1 = make_mm_chunk_stream({30, -1, -1, 31},
                                            /*mm_locs=*/{1},
                                            /*text_mask=*/{1, 0, 0, 1},
                                            {feat1},
                                            /*chunk_size=*/4,
                                            /*block_id=*/4);
        ASSERT_TRUE(stream0->isMiddleChunk());
        ASSERT_FALSE(stream1->isMiddleChunk());

        StreamGroups stream_groups({stream0, stream1});
        TensorHolder holder;
        auto         model_input_status = processor.gatherModelInput(stream_groups, holder);
        ASSERT_TRUE(model_input_status.ok()) << model_input_status.status().ToString();
        auto& model_input = model_input_status.value();

        GptModelOutputs model_output;
        model_output.all_hidden_states = torch::zeros({6, 2}, torch::kFloat32);
        SamplerOutput sampler_output;
        sampler_output.token_ids = torch::tensor({{55}, {66}}, torch::kInt32);

        processor.updatePrefillPostDraftModelInput(stream_groups, model_input, model_output, sampler_output, holder);
        EXPECT_EQ(toVec<int>(model_input.combo_tokens), (vector<int>{11, -1, -1, -1, 31, 66}));
        EXPECT_EQ(toVec<int>(model_input.text_tokens_mask), (vector<int>{1, 0, 0, 0, 1, 1}));
        EXPECT_EQ(toVec<int>(model_input.mm_features_locs), (vector<int>{2}));
        ASSERT_TRUE(model_input.multimodal_features.has_value());
        ASSERT_EQ(model_input.multimodal_features->size(), 1);
        EXPECT_TRUE(torch::equal(model_input.multimodal_features->at(0).cpu(), feat1));
    }
}

#if USING_CUDA
TEST_F(MtpBatchStreamProcessorTest, testHostLengthShadowsLifecycleAndSkipDraftDispatch) {
    autil::EnvGuard             device_input_env("RTP_LLM_DEVICE_INPUT", "1");
    ModelConfig                 model_config;
    RuntimeConfig               runtime_config;
    SpeculativeExecutionConfig  sp_config;
    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig profiling_debug_logging_config;
    CacheConfig                 cache_config = makeProcessorCacheConfig();
    ResourceContext             resource_context;
    resource_context.cache_manager = std::make_shared<KVCacheManager>(cache_config);

    model_config.max_seq_len                   = 2048;
    model_config.vocab_size                    = 1024;
    model_config.num_layers                    = 1;
    model_config.mm_model_config.is_multimodal = true;
    sp_config.gen_num_per_cycle                = 1;

    MtpBatchStreamProcessor processor(
        model_config, pd_sep_config, profiling_debug_logging_config, cache_config, sp_config, false);

    // 1) updatePrefillPostDraftModelInput preserves CPU host shadows when input/prefix live on CUDA.
    {
        auto feat                  = torch::arange(4, torch::kFloat32).reshape({2, 2});
        auto query                 = make_shared<GenerateInput>();
        query->input_ids           = torch::tensor({10, -1, -1, 11}, torch::kInt32);
        query->generate_config     = make_shared<GenerateConfig>();
        query->mm_locs             = torch::tensor({1}, torch::kInt32);
        query->text_tokens_mask    = torch::tensor({1, 0, 0, 1}, torch::kInt32);
        query->multimodal_features = {feat};
        auto stream                = make_shared<NormalGenerateStream>(
            query, model_config, runtime_config, resource_context, nullptr);
        BatchKVCacheResource addr;
        addr.resetBatchSize(1);
        addr.initGroups(cache_config.topologyPtr());
        addr.setBatchBlocks(0, "default", {1});
        stream->setKVCache(addr);
        stream->setNeedReleaseResource(false);
        stream->generate_status_->status = StreamState::RUNNING;

        TensorHolder holder;
        auto         model_input_status = processor.gatherModelInput(StreamGroups({stream}), holder);
        ASSERT_TRUE(model_input_status.ok()) << model_input_status.status().ToString();
        auto& model_input = model_input_status.value();
        ASSERT_TRUE(model_input.input_lengths.is_cuda());
        ASSERT_TRUE(model_input.prefix_lengths.is_cuda());
        ASSERT_TRUE(model_input.input_lengths_host.defined() && model_input.input_lengths_host.is_cpu());
        ASSERT_TRUE(model_input.prefix_lengths_host.defined() && model_input.prefix_lengths_host.is_cpu());

        GptModelOutputs model_output;
        model_output.all_hidden_states =
            torch::zeros({4, 2}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        SamplerOutput sampler_output;
        sampler_output.token_ids = torch::tensor({{77}}, torch::kInt32);

        processor.updatePrefillPostDraftModelInput(
            StreamGroups({stream}), model_input, model_output, sampler_output, holder);
        EXPECT_TRUE(model_input.input_lengths.is_cuda());
        EXPECT_TRUE(model_input.prefix_lengths.is_cuda());
        ASSERT_TRUE(model_input.input_lengths_host.defined() && model_input.input_lengths_host.is_cpu());
        ASSERT_TRUE(model_input.prefix_lengths_host.defined() && model_input.prefix_lengths_host.is_cpu());
        EXPECT_EQ(toVec<int32_t>(model_input.input_lengths_host), (std::vector<int32_t>{4}));
        EXPECT_EQ(toVec<int32_t>(model_input.prefix_lengths_host), (std::vector<int32_t>{0}));
        EXPECT_EQ(toVec<int32_t>(model_input.mm_features_locs), (std::vector<int32_t>{0}));

        // 2) prepareDecodeDraftModelInput clears stale host shadows.
        auto decode_stream = createContextStream(model_config, runtime_config, resource_context, {5, 6}, 1);
        decode_stream->setIsContextStream(false);
        model_input.sequence_lengths = torch::tensor({3}, torch::kInt32).cuda();
        TensorHolder decode_holder;
        processor.prepareDecodeDraftModelInput(StreamGroups({decode_stream}), model_input, decode_holder);
        EXPECT_FALSE(model_input.input_lengths_host.defined());
        EXPECT_FALSE(model_input.prefix_lengths_host.defined());
    }

    // 3) dispatchPrefill handles empty draft outputs when max_new_tokens == 1 finishes on target token #0.
    {
        auto finishing_stream = createContextStream(model_config, runtime_config, resource_context, {2, 3}, 1);
        finishing_stream->generateConfig()->max_new_tokens = 1;
        finishing_stream->setNeedReleaseResource(false);
        MergedOutput target_output;
        target_output.sampler_output.token_ids = torch::tensor({{2, 3, 7}}, torch::kInt32);
        auto status                            = processor.dispatchPrefill(
            StreamGroups({finishing_stream}), std::move(target_output), MergedOutput{}, torch::Tensor());
        ASSERT_TRUE(status.ok()) << status.ToString();
        EXPECT_TRUE(finishing_stream->hasEvent(StreamEvents::GenerateDone));
        EXPECT_EQ(finishing_stream->moveToNext(), StreamState::FINISHED);
        EXPECT_TRUE(finishing_stream->isFinished());
        EXPECT_EQ(finishing_stream->getCompleteTokenIds()->completeTokenIdsVec(0), (std::vector<int>{2, 3, 7}));
    }
}
#endif

}  // namespace rtp_llm
