
#include "gtest/gtest.h"
#include "autil/EnvUtil.h"

#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/KVCacheHashUtil.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CoordinatorCacheManager.h"
#include "rtp_llm/cpp/cache/CPSlotMapper.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/engine_base/grammar/XGrammarBackend.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/models/logits_processor/GrammarLogitsProcessor.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsProcessor.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/testing/TestBase.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/utils/Exception.h"
#include "autil/EnvUtil.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <ATen/record_function.h>
#include <future>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

using namespace std;

namespace rtp_llm {

TEST(CompleteTokenIdsTest, ImageHashIdentityAndShiftedReuseBoundaries) {
    auto input               = std::make_shared<GenerateInput>();
    input->input_ids         = torch::arange(16, torch::kInt32);
    input->generate_config   = std::make_shared<GenerateConfig>();
    auto          multimodal = std::make_shared<V41RequestInputs>();
    V41ImageInput image;
    image.start              = 4;
    image.types              = torch::zeros({8}, torch::kInt32);
    image.n_vit_h            = 2;
    image.n_vit_w            = 2;
    image.content_sha256     = std::string(64, 'a');
    image.processor_identity = std::string(64, 'b');
    multimodal->images.push_back(image);
    input->v41_inputs = multimodal;
    CompleteTokenIds tokens(1, 1, 32, 4);
    tokens.init(input);
    EXPECT_TRUE(tokens.imageCacheIdentity(0, 4).empty());
    EXPECT_FALSE(tokens.imageCacheIdentity(4, 4).empty());
    EXPECT_TRUE(tokens.isValidReuseLength(4));
    EXPECT_FALSE(tokens.isValidReuseLength(8));
    EXPECT_TRUE(tokens.isValidReuseLength(12));
    EXPECT_FALSE(tokens.isValidReuseLength(12, 8));
    CompleteTokenIds shifted(tokens, true, 2);
    EXPECT_FALSE(shifted.isValidReuseLength(6));
    EXPECT_TRUE(shifted.isValidReuseLength(10));
    EXPECT_EQ(shifted.imageCacheIdentity(2, 4)[1], 2);
    multimodal->images[0].content_sha256.clear();
    EXPECT_TRUE(tokens.isValidReuseLength(4));
    EXPECT_FALSE(tokens.isValidReuseLength(12));
    EXPECT_FALSE(tokens.isValidReuseLength(16));
}

TEST(GenerateInputTest, PrefixPreservesCustomOutputTokenIdentity) {
    GenerateInput input;
    input.input_ids                    = torch::tensor({7, 8, 9}, torch::kInt32);
    input.custom_output_token_position = 0;
    input.updatePrefix({2, 3});
    EXPECT_EQ(input.custom_output_token_position, 2);
    EXPECT_EQ(input.input_ids[input.custom_output_token_position].item<int>(), 7);
}

using ChunkedInputConfigurer = void (*)(GenerateInput&, GenerateConfig&);

class GenerateStreamBuilder {
public:
    GenerateStreamBuilder() {
        model_config_.max_seq_len = 2048;
        model_config_.vocab_size  = 1024;
    }

    CacheConfig init_config() {
        return test::makeSimpleMhaCacheConfig(
            /*layer_num=*/3, /*block_num=*/9, /*tokens_per_block=*/2, rtp_llm::DataType::TYPE_INT8);
    }

    GenerateStreamPtr createContextStream(const std::vector<int>& input_ids,
                                          const ResourceContext&  resource_context = {}) {
        return createContextStreamImpl(input_ids, runtime_config_, resource_context, nullptr);
    }

    GenerateStreamPtr createContextStream(const std::vector<int>&         input_ids,
                                          std::shared_ptr<GenerateConfig> generate_config,
                                          int                             prefix_length = 0) {
        return createContextStreamImpl(
            input_ids, runtime_config_, ResourceContext{}, nullptr, std::move(generate_config), prefix_length);
    };

    void enableHiddenStateCapture() {
        model_config_.hidden_state_capture_layer_ids = {0};
    }

    GenerateStreamPtr createChunkedContextStream(const std::vector<int>& input_ids,
                                                 RoleType                role_type  = RoleType::PREFILL,
                                                 int64_t                 chunk_size = 8,
                                                 ChunkedInputConfigurer  configure  = nullptr) {
        RuntimeConfig runtime_config                            = runtime_config_;
        runtime_config.fifo_scheduler_config.prefill_chunk_size = chunk_size;

        ResourceContext resource_context;
        resource_context.cache_manager = std::make_shared<KVCacheManager>(init_config());
        resource_context.role_type     = role_type;
        return createContextStreamImpl(input_ids, runtime_config, resource_context, configure);
    }

    GenerateStreamPtr createComplexContextStream(std::vector<int> input_ids, RoleType role = RoleType::PDFUSION) {
        autil::EnvGuard perf_scope("PERF_TEST", "1");

        auto cache_config  = init_config();
        auto cache_manager = std::make_shared<KVCacheManager>(cache_config);
        cache_manager->init();
        ResourceContext resource_context;
        resource_context.cache_manager = cache_manager;
        resource_context.reuse_cache   = true;
        resource_context.role_type     = role;

        std::shared_ptr<GenerateInput>  generate_input(new GenerateInput());
        std::shared_ptr<GenerateConfig> generate_config(new GenerateConfig());
        generate_config->num_return_sequences = 2;
        generate_input->begin_time_us         = autil::TimeUtility::currentTimeInMicroSeconds();
        generate_input->input_ids =
            torch::tensor(std::vector<int32_t>(input_ids.begin(), input_ids.end()), torch::kInt32);
        generate_input->generate_config = generate_config;
        ModelConfig   model_config;
        RuntimeConfig runtime_config;
        model_config.max_seq_len = 2048;
        model_config.vocab_size  = 1024;
        auto stream              = std::make_shared<NormalGenerateStream>(
            generate_input, model_config, runtime_config, resource_context, nullptr);

        return stream;
    }

    GenerateStreamPtr
    createDecoderStream(std::vector<int> input_ids, std::vector<int> new_token_ids, int num_return_sequences = 1) {
        std::shared_ptr<GenerateInput>  generate_input(new GenerateInput());
        std::shared_ptr<GenerateConfig> generate_config(new GenerateConfig());
        generate_config->num_return_sequences = num_return_sequences;
        ResourceContext resource_context;
        generate_input->generate_config = generate_config;
        generate_input->begin_time_us   = autil::TimeUtility::currentTimeInMicroSeconds();
        generate_input->input_ids =
            torch::tensor(std::vector<int32_t>(input_ids.begin(), input_ids.end()), torch::kInt32);
        auto stream_ptr = std::make_shared<NormalGenerateStream>(
            generate_input, model_config_, runtime_config_, resource_context, nullptr);
        stream_ptr->setIsContextStream(false);
        auto complete_ids = stream_ptr->completeTokenIds();
        std::memcpy(complete_ids.data_ptr<int32_t>() + stream_ptr->seqLength(),
                    new_token_ids.data(),
                    new_token_ids.size() * sizeof(int));
        stream_ptr->setSeqLength(stream_ptr->seqLength() + new_token_ids.size());
        return stream_ptr;
    };

    GenerateStreamPtr createMockStream(std::vector<int> input_ids, int64_t /*batch_padding*/) {
        std::shared_ptr<GenerateInput>  generate_input(new GenerateInput());
        std::shared_ptr<GenerateConfig> generate_config(new GenerateConfig());
        ResourceContext                 resource_context;
        generate_input->generate_config = generate_config;
        generate_input->input_ids =
            torch::tensor(std::vector<int32_t>(input_ids.begin(), input_ids.end()), torch::kInt32);
        return std::make_shared<NormalGenerateStream>(
            generate_input, model_config_, runtime_config_, resource_context, nullptr);
    }

private:
    GenerateStreamPtr
    createContextStreamImpl(const std::vector<int>&         input_ids,
                            const RuntimeConfig&            runtime_config,
                            const ResourceContext&          resource_context,
                            ChunkedInputConfigurer          configure,
                            std::shared_ptr<GenerateConfig> generate_config = std::make_shared<GenerateConfig>(),
                            int                             prefix_length   = 0) {
        auto generate_input             = std::make_shared<GenerateInput>();
        generate_input->generate_config = std::move(generate_config);
        generate_input->prefix_length   = prefix_length;
        generate_input->begin_time_us   = autil::TimeUtility::currentTimeInMicroSeconds();
        generate_input->input_ids =
            torch::tensor(std::vector<int32_t>(input_ids.begin(), input_ids.end()), torch::kInt32);
        if (configure) {
            configure(*generate_input, *generate_input->generate_config);
        }
        return std::make_shared<NormalGenerateStream>(
            generate_input, model_config_, runtime_config, resource_context, nullptr);
    }

    ModelConfig   model_config_;
    RuntimeConfig runtime_config_;
};

class GenerateStreamTest: public DeviceTestBase {
protected:
    std::shared_ptr<GrammarLogitsProcessor> makeTimeoutGrammarProcessor() {
        std::vector<std::string> vocab;
        for (int i = 0; i < 128; ++i) {
            vocab.emplace_back(1, static_cast<char>(i));
        }
        xgrammar::TokenizerInfo tokenizer_info(vocab, xgrammar::VocabType::RAW, 128, std::vector<int32_t>{0});
        GrammarConfig           config;
        config.num_workers = 1;
        auto backend       = XGrammarBackend::create(tokenizer_info.SerializeJSON(), config);
        auto matcher       = backend->createMatcherFromKey({"regex", "a*"});
        EXPECT_TRUE(matcher.ok()) << matcher.status().ToString();
        if (!matcher.ok()) {
            return nullptr;
        }
        auto processor = std::make_shared<GrammarLogitsProcessor>(matcher.value());
        // The native startup boundary requires a positive budget; force only the
        // test instance to count each synchronous update as slow without sleeping.
        processor->update_timeout_ms_ = 0;
        return processor;
    }

    // Chunk windows are active only after the stream reaches RUNNING.
    static void markRunning(const GenerateStreamPtr& stream) {
        stream->generate_status_->status = StreamState::RUNNING;
    }

    static GenerateStreamPtr createMtpProbabilityStream(bool streaming, RoleType role = RoleType::PDFUSION) {
        GenerateStreamBuilder builder;
        auto                  stream = builder.createChunkedContextStream({9}, role, 0);
        markRunning(stream);
        auto config              = stream->generateConfig();
        config->return_all_probs = ReturnAllProbsMode::DEFAULT;
        config->is_streaming     = streaming;
        config->max_new_tokens   = 4;
        config->min_new_tokens   = 0;
        config->ignore_eos       = true;
        config->aux_info         = true;
        auto buffer              = std::make_shared<SpeculativeExecutorStreamOutput>();
        buffer->tokens           = torch::zeros({1, 2}, torch::kInt32);
        stream->setSPOutputBuffer(buffer);
        return stream;
    }

    static std::vector<int> makeInputIds(int count) {
        std::vector<int> input_ids(count);
        std::iota(input_ids.begin(), input_ids.end(), 1);
        return input_ids;
    }

    static GenerateStreamPtr createRunningMiddleChunk() {
        GenerateStreamBuilder builder;
        auto                  stream = builder.createChunkedContextStream(makeInputIds(10));
        markRunning(stream);
        EXPECT_TRUE(stream->isMiddleChunk());
        return stream;
    }

    static void expectChunkWindow(const GenerateStreamPtr& stream, int prefix, int length, bool is_last) {
        EXPECT_EQ(stream->prefixLength(), prefix);
        EXPECT_EQ(stream->currentChunkLen(), length);
        EXPECT_EQ(stream->contextLength(), length);
        EXPECT_EQ(stream->isLastChunk(), is_last);
        EXPECT_EQ(stream->isMiddleChunk(), !is_last);
    }

    static void
    expectMiddleChunkWorkerError(const GenerateStreamPtr& stream, int original_reuse_length, int original_seq_length) {
        EXPECT_TRUE(stream->hasError());
        EXPECT_EQ(stream->statusInfo().code(), ErrorCode::EXECUTION_EXCEPTION);
        EXPECT_EQ(stream->reuseLength(), original_reuse_length);
        EXPECT_EQ(stream->seqLength(), original_seq_length);
        EXPECT_TRUE(stream->isContextStream());
    }

    static GenerateStreamPtr createMtpCacheStream(
        CacheConfig config, int seq_len, int reserve_step, int cp_size = 1, bool prepare_decode = true) {
        auto manager = std::make_shared<KVCacheManager>(config);
        EXPECT_TRUE(manager->init());
        if (cp_size > 1) {
            auto mapper              = std::make_shared<CPSlotMapper>(0, cp_size, config.seq_size_per_block);
            manager->cp_slot_mapper_ = mapper;
            manager->coordinator_manager_->setCPSlotMapper(mapper);
        }
        ResourceContext resource;
        resource.cache_manager = manager;
        resource.role_type     = RoleType::DECODE;
        auto input             = std::make_shared<GenerateInput>();
        input->input_ids       = torch::tensor(makeInputIds(seq_len), torch::kInt32);
        input->generate_config = std::make_shared<GenerateConfig>();
        input->begin_time_us   = autil::TimeUtility::currentTimeInMicroSeconds();
        ModelConfig model;
        model.max_seq_len                  = 256;
        model.vocab_size                   = 1024;
        model.attn_config.tokens_per_block = config.seq_size_per_block;
        auto stream = std::make_shared<NormalGenerateStream>(input, model, RuntimeConfig{}, resource, nullptr);
        stream->setReserveStep(reserve_step);
        EXPECT_TRUE(stream->initKVBlock().ok());
        if (prepare_decode) {
            stream->setIsContextStream(false);
            EXPECT_TRUE(stream->streamCacheResource().incrKVBlock().ok());
        }
        markRunning(stream);
        return stream;
    }

    static torch::Tensor cacheTable(const GenerateStreamPtr& stream, bool kernel = false) {
        const auto& resource = stream->kvCache();
        const auto  tag      = resource.cacheResource().groupTags().front();
        const auto& ids      = kernel ? resource.kernelBlocks(0, tag) : resource.blocks(0, tag);
        return torch::tensor(ids, torch::kInt32).reshape({1, 1, static_cast<int64_t>(ids.size())});
    }

    static std::shared_ptr<void> pendingMtpCacheSnapshot(const GenerateStreamPtr& stream, int next_bound) {
        GenerateStream::MtpAsyncDeviceState state;
        state.next_kv_cache_block_id_gpu        = cacheTable(stream).to(torch::kCUDA);
        state.next_kv_cache_kernel_block_id_gpu = cacheTable(stream, true).to(torch::kCUDA);
        state.previous_seq_len_upper_bound      = stream->seqLength();
        state.next_seq_len_upper_bound          = next_bound;
        stream->setMtpAsyncDeviceState(std::move(state));
        stream->incPendingAsyncBookkeeping();
        return std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
    }
};

class StreamCommitRecordingProcessor: public BaseLogitsProcessor {
public:
    std::optional<ErrorInfo> process(const SamplerInputs&, size_t, size_t) override {
        return std::nullopt;
    }

    void updateMultiSeqStatus(const std::vector<int>&) override {}

    std::optional<ErrorInfo> updateStatus(const torch::Tensor& new_tokens, int32_t num_new_tokens) override {
        const auto* tokens = new_tokens.data_ptr<int32_t>();
        committed_tokens.insert(committed_tokens.end(), tokens, tokens + num_new_tokens);
        return std::nullopt;
    }

    std::optional<int64_t> committedOutputLen() const override {
        return static_cast<int64_t>(committed_tokens.size());
    }

    std::vector<int32_t> committed_tokens;
};

TEST_F(GenerateStreamTest, CompactLogprobsAcceptDefaultAndExplicitSingleSequence) {
    ModelConfig model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 10;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;
    resource_context.cache_manager = std::make_shared<KVCacheManager>(GenerateStreamBuilder().init_config());
    resource_context.cache_manager->init();
    for (const int sequences : {0, 1}) {
        auto input                                   = std::make_shared<GenerateInput>();
        input->input_ids                             = torch::tensor({2}, torch::kInt32);
        input->generate_config                       = std::make_shared<GenerateConfig>();
        input->generate_config->num_return_sequences = sequences;
        input->generate_config->return_logprobs      = true;
        input->generate_config->max_new_tokens       = 1;
        auto stream =
            std::make_shared<NormalGenerateStream>(input, model_config, runtime_config, resource_context, nullptr);
        EXPECT_EQ(stream->maxBatchSize(), 1);
        stream->generate_status_->status = StreamState::RUNNING;
        stream->update({.new_tokens            = torch::tensor({{3}}, torch::kInt32),
                        .num_new_tokens        = 1,
                        .token_logprobs        = torch::tensor({{-0.25f}}),
                        .top_logprob_token_ids = torch::empty({1, 1, 0}, torch::kInt32),
                        .top_logprobs          = torch::empty({1, 1, 0}, torch::kFloat32)});
        auto result = stream->nextOutput(100);
        ASSERT_TRUE(result.ok());
        const auto& output = result.value().generate_outputs.at(0);
        ASSERT_TRUE(output.token_logprobs.has_value());
        EXPECT_TRUE(torch::equal(output.token_logprobs.value(), torch::tensor({-0.25f})));
    }
}

TEST_F(GenerateStreamTest, CompactLogprobsFollowAcceptedBatchTermination) {
    for (const bool speculative : {false, true}) {
        for (const bool thinking_prefix : {false, true}) {
            for (const bool streaming : {false, true}) {
                for (const std::string termination : {"eos", "stop", "max_tokens"}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "speculative=" << speculative << " thinking_prefix=" << thinking_prefix
                                 << " streaming=" << streaming << " termination=" << termination);
                    ModelConfig model_config;
                    model_config.max_seq_len                 = 32;
                    model_config.vocab_size                  = 10;
                    model_config.special_tokens.eos_token_id = termination == "eos" ? 6 : 9;
                    RuntimeConfig   runtime_config;
                    ResourceContext resource_context;
                    resource_context.cache_manager =
                        std::make_shared<KVCacheManager>(GenerateStreamBuilder().init_config());
                    resource_context.cache_manager->init();
                    auto input                 = std::make_shared<GenerateInput>();
                    input->input_ids           = torch::tensor({2}, torch::kInt32);
                    input->generate_config     = std::make_shared<GenerateConfig>();
                    auto& config               = *input->generate_config;
                    config.return_logprobs     = true;
                    config.top_logprobs        = 1;
                    config.is_streaming        = streaming;
                    config.max_new_tokens      = termination == "max_tokens" ? 2 + int(thinking_prefix) : 12;
                    config.in_think_mode       = thinking_prefix;
                    config.end_think_token_ids = {4};
                    if (termination == "stop") {
                        config.stop_words_list = {{5, 6}};
                    }
                    auto stream = std::make_shared<NormalGenerateStream>(
                        input, model_config, runtime_config, resource_context, nullptr);
                    stream->generate_status_->status = StreamState::RUNNING;
                    const auto tokens                = thinking_prefix ? torch::tensor({{4, 5, 6, 7}}, torch::kInt32) :
                                                                         torch::tensor({{5, 6, 7}}, torch::kInt32);
                    const auto logprobs              = torch::tensor({{-0.1f, -0.2f, -0.3f}}, torch::kFloat32);
                    const auto top_ids               = torch::tensor({5, 6, 7}, torch::kInt32).reshape({1, 3, 1});
                    if (speculative) {
                        auto buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
                        buffer->tokens = torch::zeros({1, 2}, torch::kInt32);
                        stream->setSPOutputBuffer(buffer);
                        StreamSpecUpdateInfo update_info{
                            .new_tokens          = tokens,
                            .num_new_tokens      = static_cast<int>(tokens.size(1)),
                            .draft_tokens        = torch::Tensor(),
                            .draft_hidden_states = torch::Tensor(),
                            .draft_token_probs   = torch::Tensor(),
                        };
                        update_info.token_logprobs        = logprobs;
                        update_info.top_logprob_token_ids = top_ids;
                        update_info.top_logprobs          = logprobs.unsqueeze(2);
                        update_info.logprobs_offset       = int(thinking_prefix);
                        stream->specUpdate(update_info);
                    } else {
                        StreamUpdateInfo update_info{
                            .new_tokens            = tokens,
                            .num_new_tokens        = static_cast<int>(tokens.size(1)),
                            .token_logprobs        = logprobs,
                            .top_logprob_token_ids = top_ids,
                            .top_logprobs          = logprobs.unsqueeze(2),
                            .logprobs_offset       = int(thinking_prefix),
                        };
                        stream->update(update_info);
                    }
                    ASSERT_FALSE(stream->hasError());
                    auto result = stream->nextOutput(100);
                    ASSERT_TRUE(result.ok());
                    const auto& output = result.value().generate_outputs.at(0);
                    EXPECT_TRUE(output.finished);
                    const auto expected_tokens = thinking_prefix ? torch::tensor({{4, 5, 6}}, torch::kInt32) :
                                                                   torch::tensor({{5, 6}}, torch::kInt32);
                    EXPECT_TRUE(torch::equal(output.output_ids, expected_tokens));
                    EXPECT_EQ(stream->seqLength(), input->inputLength() + expected_tokens.size(1));
                    EXPECT_EQ(output.logprobs_offset, int(thinking_prefix));
                    ASSERT_EQ(output.logprobs_count, 2);
                    ASSERT_TRUE(output.token_logprobs.has_value());
                    ASSERT_TRUE(output.top_logprob_token_ids.has_value());
                    ASSERT_TRUE(output.top_logprobs.has_value());
                    EXPECT_TRUE(torch::equal(output.token_logprobs.value(), logprobs[0].narrow(0, 0, 2)));
                    EXPECT_TRUE(torch::equal(output.top_logprob_token_ids.value(), top_ids[0].narrow(0, 0, 2)));
                    EXPECT_TRUE(torch::equal(output.top_logprobs.value(), logprobs[0].narrow(0, 0, 2).unsqueeze(1)));
                }
            }
        }
    }
}

TEST_F(GenerateStreamTest, SplitStreamingSpeculativeOutputNarrowsLogprobsPerFrame) {
    for (const bool thinking_prefix : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "thinking_prefix=" << thinking_prefix);
        auto stream              = createMtpProbabilityStream(true);
        auto config              = stream->generateConfig();
        config->max_new_tokens   = 8;
        config->aux_info         = false;
        config->return_logprobs  = true;
        config->top_logprobs     = 1;
        config->in_think_mode    = thinking_prefix;
        config->end_think_token_ids = {4};

        const auto tokens = thinking_prefix ? torch::tensor({{4, 5, 6}}, torch::kInt32) :
                                              torch::tensor({{5, 6, 7}}, torch::kInt32);
        // In think mode the leading end-think token has no content logprob, so the update carries two.
        const int  logprob_count = thinking_prefix ? 2 : 3;
        const auto logprobs      = torch::tensor({{-0.1f, -0.2f, -0.3f}}, torch::kFloat32).narrow(1, 0, logprob_count);
        const auto top_ids       = torch::tensor({5, 6, 7}, torch::kInt32).narrow(0, 0, logprob_count).reshape({1, logprob_count, 1});
        auto       expected_probs = torch::arange(1, 13, torch::kFloat32).reshape({1, 3, 4});
        expected_probs            = expected_probs / expected_probs.sum(-1, true);

        StreamSpecUpdateInfo update{tokens, 3, {}, {}, {}};
        update.all_probs             = expected_probs;
        update.update_remote_generate = false;
        update.token_logprobs        = logprobs;
        update.top_logprob_token_ids = top_ids;
        update.top_logprobs          = logprobs.unsqueeze(2);
        update.logprobs_offset       = thinking_prefix ? 1 : 0;
        stream->step();
        stream->specUpdate(update);
        ASSERT_FALSE(stream->hasError()) << stream->statusInfo().ToString();

        for (int frame = 0; frame < 3; ++frame) {
            SCOPED_TRACE(frame);
            auto result = stream->nextOutput(100);
            ASSERT_TRUE(result.ok()) << result.status().ToString();
            const auto& output = result.value().generate_outputs.at(0);
            EXPECT_TRUE(torch::equal(output.output_ids, tokens.narrow(1, frame, 1)));
            ASSERT_TRUE(output.aux_info.all_probs.has_value());
            EXPECT_TRUE(torch::equal(*output.aux_info.all_probs, expected_probs.select(1, frame)));
            const bool has_logprob = !thinking_prefix || frame > 0;
            EXPECT_EQ(output.logprobs_offset, has_logprob ? 0 : 1);
            EXPECT_EQ(output.logprobs_count, has_logprob ? 1 : 0);
            ASSERT_EQ(output.token_logprobs.has_value(), has_logprob);
            if (has_logprob) {
                const int idx = thinking_prefix ? frame - 1 : frame;
                EXPECT_TRUE(torch::equal(output.token_logprobs.value(), logprobs[0].narrow(0, idx, 1)));
                EXPECT_TRUE(torch::equal(output.top_logprob_token_ids.value(), top_ids[0].narrow(0, idx, 1)));
            }
        }
        EXPECT_FALSE(stream->hasOutput());
    }
}

template<typename T>
void waitForConsumer(std::future<T>& future, const std::shared_ptr<NormalGenerateStream>& stream) {
    const auto status = future.wait_for(std::chrono::seconds(5));
    if (status != std::future_status::ready) {
        stream->reportError(ErrorCode::EXECUTION_EXCEPTION, "test consumer timed out");
    }
    EXPECT_EQ(status, std::future_status::ready);
    future.wait();
}

void updateOneToken(const GenerateStreamPtr& stream, int token_id) {
    const auto new_tokens = torch::full(
        {static_cast<int64_t>(stream->currentBatchSize()), 1}, token_id, torch::TensorOptions().dtype(torch::kInt32));
    stream->update({new_tokens,
                    1,
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor()});
}

TEST_F(GenerateStreamTest, testConstruct) {
    auto builder = GenerateStreamBuilder();
    auto stream1 = builder.createContextStream({{1, 2, 3, 4, 5}, {}});
    auto stream2 = builder.createDecoderStream({1, 2, 3, 4, 5}, {1, 2, 3});
}

TEST_F(GenerateStreamTest, CacheExposedWaitIncludesRetriedLoadWindow) {
    GenerateStreamBuilder builder;
    auto                  stream = builder.createContextStream({1, 2, 3});
    stream->recordLoadingCacheStartTime();
    const auto first_start_us = autil::TimeUtility::currentTimeInMicroSeconds();
    stream->startCacheExposedWait(first_start_us);
    stream->endCacheExposedWait(first_start_us + 100);
    stream->recordLoadingCacheDoneTime();
    EXPECT_EQ(stream->getTimeInfo().cache_exposed_wait_us, 100);

    // A retry enters LOADING_CACHE again after the first completion marker.
    stream->startCacheExposedWait(autil::TimeUtility::currentTimeInMicroSeconds() - 1000);
    stream->recordLoadingCacheDoneTime();
    EXPECT_GE(stream->getTimeInfo().cache_exposed_wait_us, 1100);
}

TEST_F(GenerateStreamTest, PublishedVerifiedDraftCountsIgnoreFinishedRowsInSharedRound) {
    autil::EnvGuard perf("PERF_TEST", "0");
    auto            builder = GenerateStreamBuilder();
    auto            make    = [&](int max_new_tokens) {
        auto stream                              = builder.createContextStream({1, 2, 3});
        stream->generateConfig()->max_new_tokens = max_new_tokens;
        stream->generateConfig()->aux_info       = true;
        stream->generateConfig()->is_streaming   = true;
        stream->generate_status_->status.store(StreamState::RUNNING);
        auto buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
        buffer->tokens = torch::zeros({1, 1}, torch::kInt32);
        stream->setSPOutputBuffer(buffer);
        return stream;
    };
    auto finished = make(1);
    auto live     = make(16);
    auto commit   = [](const GenerateStreamPtr& stream, int64_t verified) {
        StreamSpecUpdateInfo update{torch::tensor({{17}}, torch::kInt32), 1, torch::Tensor(), {}, {}};
        update.speculative_propose_step = 5;
        update.verified_draft_tokens    = verified;
        stream->specUpdate(update);
    };
    EXPECT_EQ(finished->speculativeVerifiedDraftTokens(), 0);
    commit(finished, 3);
    commit(live, 3);
    ASSERT_TRUE(finished->hasEvent(StreamEvents::GenerateDone));
    finished->generate_status_->status.store(StreamState::FINISHED);
    // The asynchronous next shared result contains both rows; only the live
    // row publishes. Nominal 3*sum(R)=9 differs from actual published V=11.
    commit(finished, 5);
    commit(live, 5);
    EXPECT_EQ(finished->spIterCount(), 1);
    EXPECT_EQ(live->spIterCount(), 2);
    EXPECT_EQ(finished->speculativeVerifiedDraftTokens(), 3);
    EXPECT_EQ(live->speculativeVerifiedDraftTokens(), 8);
    auto output = finished->nextOutput(1);
    ASSERT_TRUE(output.ok());
    EXPECT_EQ(output.value().generate_outputs[0].aux_info.speculative_verified_draft_tokens, 3);
}

TEST_F(GenerateStreamTest, PublishedVerifiedDraftCountsZeroAndUnknownAreSticky) {
    autil::EnvGuard perf("PERF_TEST", "0");
    auto            builder = GenerateStreamBuilder();
    for (const auto& budgets : std::vector<std::vector<int64_t>>{{0, 2, 5}, {3, -1, 2}}) {
        auto stream                              = builder.createContextStream({1, 2, 3});
        stream->generateConfig()->max_new_tokens = 16;
        auto buffer                              = std::make_shared<SpeculativeExecutorStreamOutput>();
        buffer->tokens                           = torch::zeros({1, 1}, torch::kInt32);
        stream->setSPOutputBuffer(buffer);
        for (const auto budget : budgets) {
            StreamSpecUpdateInfo update{torch::tensor({{17}}, torch::kInt32), 1, torch::Tensor(), {}, {}};
            update.speculative_propose_step = 5;
            update.verified_draft_tokens    = budget;
            stream->specUpdate(update);
            ASSERT_FALSE(stream->hasError()) << stream->statusInfo().ToString();
        }
        EXPECT_EQ(stream->spIterCount(), 3);
        EXPECT_EQ(stream->speculativeVerifiedDraftTokens(), budgets[0] == 0 ? 7 : -1);
        // An error packet is rejected at the same pre-publication guard as A/R.
        StreamSpecUpdateInfo error{torch::tensor({{18}}, torch::kInt32), 1, torch::Tensor(), {}, {}};
        error.speculative_propose_step = 5;
        error.verified_draft_tokens    = 5;
        error.error_info               = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "deliberate update error");
        stream->specUpdate(error);
        EXPECT_EQ(stream->spIterCount(), 3);
        EXPECT_EQ(stream->speculativeVerifiedDraftTokens(), budgets[0] == 0 ? 7 : -1);
    }
}

TEST_F(GenerateStreamTest, PublishedVerifiedDraftCountPrecedesTerminalWindowClipping) {
    autil::EnvGuard perf("PERF_TEST", "0");
    auto            builder = GenerateStreamBuilder();
    ResourceContext context;
    context.cache_manager = std::make_shared<KVCacheManager>(builder.init_config());
    ASSERT_TRUE(context.cache_manager->init());
    auto stream                              = builder.createContextStream({1, 2, 3}, context);
    stream->generateConfig()->max_new_tokens = 1;
    stream->generateConfig()->aux_info       = true;
    auto buffer                              = std::make_shared<SpeculativeExecutorStreamOutput>();
    buffer->tokens                           = torch::zeros({1, 6}, torch::kInt32);
    stream->setSPOutputBuffer(buffer);
    StreamSpecUpdateInfo update{torch::tensor({{17, 18, 19, 20, 21, 22}}, torch::kInt32), 6, torch::Tensor(), {}, {}};
    update.speculative_propose_step = 5;
    update.accepted_draft_tokens    = 5;
    update.verified_draft_tokens    = 5;
    stream->specUpdate(update);
    ASSERT_FALSE(stream->hasError()) << stream->statusInfo().ToString();
    EXPECT_EQ(stream->outputTokenLen(), 1);
    EXPECT_EQ(stream->spIterCount(), 1);
    EXPECT_EQ(stream->speculativeVerifiedDraftTokens(), 5);
    auto output = stream->nextOutput(1);
    ASSERT_TRUE(output.ok());
    EXPECT_EQ(output.value().generate_outputs[0].aux_info.speculative_verified_draft_tokens, 5);
}

TEST_F(GenerateStreamTest, generationPrefillCudaGraphReplayStatusIsReturnedInAuxInfo) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createComplexContextStream({1, 2, 3}));
    stream->generateConfig()->num_return_sequences = 1;
    stream->generateConfig()->max_new_tokens       = 4;
    stream->generateConfig()->aux_info             = true;
    /** Streaming exposes prefill output without ending the request before the decode update. */
    stream->generateConfig()->is_streaming = true;
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);

    const auto       new_tokens = torch::tensor({{42}}, torch::kInt32);
    StreamUpdateInfo update_info{new_tokens,
                                 1,
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor(),
                                 torch::Tensor()};
    update_info.generation_prefill_cuda_graph_status = GenerationPrefillCudaGraphStatus::REPLAYED;
    stream->update(update_info);
    ASSERT_FALSE(stream->hasEvent(StreamEvents::GenerateDone));

    auto output_result = stream->nextOutput(1000);
    ASSERT_TRUE(output_result.ok());
    ASSERT_EQ(output_result.value().generate_outputs.size(), 1);
    EXPECT_EQ(output_result.value().generate_outputs[0].aux_info.generation_prefill_cuda_graph_status, "replayed");

    // A later decode update carries the default status and must not erase the
    // request's meaningful prefill result.
    StreamUpdateInfo decode_update{torch::tensor({{43}}, torch::kInt32),
                                   1,
                                   torch::Tensor(),
                                   torch::Tensor(),
                                   torch::Tensor(),
                                   torch::Tensor(),
                                   torch::Tensor(),
                                   torch::Tensor(),
                                   torch::Tensor(),
                                   torch::Tensor()};
    stream->update(decode_update);
    auto decode_output_result = stream->nextOutput(1000);
    ASSERT_TRUE(decode_output_result.ok());
    ASSERT_EQ(decode_output_result.value().generate_outputs.size(), 1);
    EXPECT_EQ(decode_output_result.value().generate_outputs[0].aux_info.generation_prefill_cuda_graph_status,
              "replayed");
}

TEST_F(GenerateStreamTest, threeGrammarUpdateTimeoutsKeepDecodeOutputAndDisableOnlyGrammar) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));
    stream->generateConfig()->max_new_tokens = 8;
    stream->generateConfig()->is_streaming   = true;
    stream->generateConfig()->aux_info       = true;
    stream->generate_status_->status.store(StreamState::RUNNING);
    auto processor = makeTimeoutGrammarProcessor();
    ASSERT_TRUE(processor);
    stream->sampling_state_.logits_processors.push_back(processor);
    EXPECT_FALSE(stream->xgrammarUpdateTimedOut());

    for (int round = 0; round < 8; ++round) {
        SCOPED_TRACE(round);
        // A fast third commit resets the first two slow samples. The next
        // three slow commits disable grammar; subsequent fast commits keep it off.
        processor->update_timeout_ms_ = round == 2 || round >= 6 ? std::numeric_limits<int>::max() : 0;
        SamplerInputs inputs;
        inputs.logits = torch::zeros({1, 128}, torch::kFloat32);
        ASSERT_FALSE(processor->process(inputs, 0, 1).has_value());
        EXPECT_EQ(inputs.logits[0]['a'].item<float>(), 0.0f);
        if (round < 6) {
            EXPECT_LT(inputs.logits[0]['b'].item<float>(), -1e20f);
        } else {
            EXPECT_TRUE(torch::equal(inputs.logits, torch::zeros_like(inputs.logits)));
        }
        const int32_t token = round < 6 ? 'a' : 'b';
        updateOneToken(stream, token);
        ASSERT_FALSE(stream->hasError()) << stream->statusInfo().ToString();
        EXPECT_FALSE(stream->hasEvent(StreamEvents::Error));
        EXPECT_EQ(stream->xgrammarUpdateTimedOut(), round >= 5);
        EXPECT_EQ(processor->updateTimedOut(), round >= 5);
        EXPECT_EQ(stream->outputTokenLen(), round + 1);
        EXPECT_EQ(processor->committedOutputLen(), round + 1);
        EXPECT_TRUE(processor->isStateful());
        EXPECT_FALSE(stream->validateLogitsProcessorState().has_value());
        ASSERT_TRUE(stream->hasOutput());

        auto output = stream->nextOutput(1);
        ASSERT_TRUE(output.ok()) << output.status().ToString();
        ASSERT_EQ(output.value().generate_outputs.size(), 1);
        const auto& generated = output.value().generate_outputs[0];
        EXPECT_TRUE(torch::equal(generated.output_ids, torch::full({1, 1}, token, torch::kInt32)));
        EXPECT_EQ(generated.aux_info.xgrammar_update_timeout, round >= 5);
        EXPECT_EQ(generated.finished, round == 7);
        if (round == 1 || round == 4) {
            // Empty updates at the stream/processor boundary neither add a
            // sample nor erase the two pending slow commits.
            for (const int budget : {0, std::numeric_limits<int>::max()}) {
                processor->update_timeout_ms_ = budget;
                ASSERT_FALSE(stream->updateLogitProcessorStatus(torch::empty({1, 0}, torch::kInt32), 0).has_value());
                EXPECT_FALSE(stream->xgrammarUpdateTimedOut());
                EXPECT_EQ(processor->committedOutputLen(), round + 1);
            }
        }
    }
    EXPECT_FALSE(stream->hasOutput());
    auto finished = stream->nextOutput(1);
    ASSERT_FALSE(finished.ok());
    EXPECT_EQ(finished.status().code(), ErrorCode::FINISHED);
}

TEST_F(GenerateStreamTest, threeGrammarUpdateTimeoutsKeepMtpOutputIncludingMaxTokensBoundary) {
    // Finish on the third slow commit or the following degraded commit,
    // with both complete and truncated two-token MTP windows.
    for (const int max_new_tokens : {5, 6, 7, 8}) {
        SCOPED_TRACE(max_new_tokens);
        auto builder = GenerateStreamBuilder();
        // Successful multi-token commits consult the cache topology even when
        // this MHA fixture has no linear-attention blocks to swap.
        ResourceContext resource_context;
        resource_context.cache_manager = std::make_shared<KVCacheManager>(builder.init_config());
        ASSERT_TRUE(resource_context.cache_manager->init());
        auto stream = std::dynamic_pointer_cast<NormalGenerateStream>(
            builder.createContextStream({1, 2, 3}, resource_context));
        ASSERT_EQ(stream->currentBatchSize(), 1);
        stream->generateConfig()->max_new_tokens = max_new_tokens;
        stream->generateConfig()->is_streaming   = max_new_tokens != 6;
        stream->generateConfig()->aux_info       = true;
        stream->generate_status_->status.store(StreamState::RUNNING);
        auto processor = makeTimeoutGrammarProcessor();
        ASSERT_TRUE(processor);
        stream->sampling_state_.logits_processors.push_back(processor);
        auto sp_output_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_output_buffer->tokens = torch::zeros({1, 2}, torch::kInt32);
        stream->setSPOutputBuffer(sp_output_buffer);
        EXPECT_FALSE(stream->xgrammarUpdateTimedOut());

        for (int round = 0; round < (max_new_tokens + 1) / 2; ++round) {
            SCOPED_TRACE(round);
            const int32_t        token = round < 3 ? 'a' : 'b';
            StreamSpecUpdateInfo update_info{
                .new_tokens          = torch::full({1, 2}, token, torch::kInt32),
                .num_new_tokens      = 2,
                .draft_tokens        = torch::Tensor(),
                .draft_hidden_states = torch::Tensor(),
                .draft_token_probs   = torch::Tensor(),
            };
            stream->specUpdate(update_info);
            ASSERT_FALSE(stream->hasError()) << stream->statusInfo().ToString();
            EXPECT_FALSE(stream->hasEvent(StreamEvents::Error));
            EXPECT_EQ(stream->xgrammarUpdateTimedOut(), round >= 2);
            EXPECT_EQ(processor->updateTimedOut(), round >= 2);
            const int committed = std::min((round + 1) * 2, max_new_tokens);
            EXPECT_EQ(stream->outputTokenLen(), committed);
            EXPECT_EQ(processor->committedOutputLen(), committed);
            EXPECT_TRUE(processor->isStateful());
            EXPECT_FALSE(stream->validateLogitsProcessorState().has_value());
            EXPECT_EQ(sp_output_buffer->tokens[0][0].item<int32_t>(), token);

            const bool finished = committed == max_new_tokens;
            if (!stream->isStreaming() && !finished) {
                EXPECT_FALSE(stream->hasOutput());
                continue;
            }
            ASSERT_TRUE(stream->hasOutput());
            auto output = stream->nextOutput(1);
            ASSERT_TRUE(output.ok()) << output.status().ToString();
            ASSERT_EQ(output.value().generate_outputs.size(), 1);
            const auto& generated  = output.value().generate_outputs[0];
            const int   output_len = stream->isStreaming() ? committed - round * 2 : max_new_tokens;
            EXPECT_TRUE(torch::equal(generated.output_ids, torch::full({1, output_len}, token, torch::kInt32)));
            EXPECT_EQ(generated.aux_info.xgrammar_update_timeout, round >= 2);
            EXPECT_EQ(generated.finished, finished);
        }
        EXPECT_FALSE(stream->hasOutput());
        auto finished = stream->nextOutput(1);
        ASSERT_FALSE(finished.ok());
        EXPECT_EQ(finished.status().code(), ErrorCode::FINISHED);
    }
}

TEST_F(GenerateStreamTest, threeGrammarVerifyTimeoutsSurviveFastMtpCommitsAndReachAuxInfo) {
    constexpr int   kStep   = 2;
    constexpr int   kVocab  = 128;
    constexpr int   kWords  = kVocab / 32;
    auto            builder = GenerateStreamBuilder();
    ResourceContext resource_context;
    resource_context.cache_manager = std::make_shared<KVCacheManager>(builder.init_config());
    ASSERT_TRUE(resource_context.cache_manager->init());
    auto stream = std::dynamic_pointer_cast<NormalGenerateStream>(
        builder.createContextStream({1, 2, 3}, resource_context));
    ASSERT_EQ(stream->currentBatchSize(), 1);
    stream->generateConfig()->max_new_tokens = 8;
    stream->generateConfig()->is_streaming   = true;
    stream->generateConfig()->aux_info       = true;
    stream->generate_status_->status.store(StreamState::RUNNING);
    auto processor = makeTimeoutGrammarProcessor();
    ASSERT_TRUE(processor);
    stream->sampling_state_.logits_processors.push_back(processor);
    auto sp_output_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer->tokens = torch::zeros({1, 2}, torch::kInt32);
    stream->setSPOutputBuffer(sp_output_buffer);

    for (int round = 0; round < 4; ++round) {
        SCOPED_TRACE(round);
        const int32_t                    draft[] = {'a', 'b'};
        std::vector<int32_t>             mask((kStep + 1) * kWords, 0);
        const SpecLogitsProcessorRequest request{draft, kStep, mask.data(), kWords, kVocab};
        processor->update_timeout_ms_ = round < 3 ? 0 : std::numeric_limits<int>::max();
        const auto cap                = processor->prepareSpeculative(request);
        ASSERT_TRUE(cap.ok()) << cap.status().ToString();
        EXPECT_EQ(cap.value(), round < 3 ? 1 : kStep);
        EXPECT_EQ(processor->committedOutputLen(), round * kStep);
        EXPECT_EQ(stream->outputTokenLen(), round * kStep);
        EXPECT_EQ(stream->xgrammarUpdateTimedOut(), round >= 2);
        if (round < 3) {
            // Both rows preceding the rejected draft token retain the grammar.
            for (int row = 0; row < 2; ++row) {
                EXPECT_NE(static_cast<uint32_t>(mask[row * kWords + 'a' / 32]) & (1u << ('a' % 32)), 0u);
                EXPECT_EQ(static_cast<uint32_t>(mask[row * kWords + 'b' / 32]) & (1u << ('b' % 32)), 0u);
            }
        } else {
            // Only the next verification bypasses grammar, including the bonus row.
            for (const auto word : mask) {
                EXPECT_EQ(word, SpecLogitsProcessorRequest::kBitmaskAllowAll);
            }
        }

        // These commits are always fast. They must not erase the independent
        // verify streak. The third round keeps its computed result; b can first
        // be produced by the following unconstrained verification.
        processor->update_timeout_ms_ = std::numeric_limits<int>::max();
        const auto accepted =
            torch::tensor(std::vector<int32_t>{'a', round < 3 ? 'a' : 'b'}, torch::kInt32).reshape({1, kStep});
        StreamSpecUpdateInfo update_info{
            .new_tokens          = accepted,
            .num_new_tokens      = kStep,
            .draft_tokens        = torch::Tensor(),
            .draft_hidden_states = torch::Tensor(),
            .draft_token_probs   = torch::Tensor(),
        };
        stream->specUpdate(update_info);
        ASSERT_FALSE(stream->hasError()) << stream->statusInfo().ToString();
        EXPECT_EQ(processor->committedOutputLen(), (round + 1) * kStep);
        EXPECT_TRUE(processor->isStateful());
        EXPECT_EQ(stream->outputTokenLen(), (round + 1) * kStep);
        EXPECT_FALSE(stream->validateLogitsProcessorState().has_value());
        EXPECT_EQ(stream->xgrammarUpdateTimedOut(), round >= 2);
        EXPECT_EQ(sp_output_buffer->tokens[0][0].item<int32_t>(), round < 3 ? 'a' : 'b');
        ASSERT_TRUE(stream->hasOutput());
        auto output = stream->nextOutput(1);
        ASSERT_TRUE(output.ok()) << output.status().ToString();
        ASSERT_EQ(output.value().generate_outputs.size(), 1);
        const auto& generated = output.value().generate_outputs[0];
        EXPECT_TRUE(torch::equal(generated.output_ids, accepted));
        EXPECT_EQ(generated.aux_info.xgrammar_update_timeout, round >= 2);
        EXPECT_EQ(generated.finished, round == 3);
    }
    auto finished = stream->nextOutput(1);
    ASSERT_FALSE(finished.ok());
    EXPECT_EQ(finished.status().code(), ErrorCode::FINISHED);
}

TEST_F(GenerateStreamTest, grammarRejectionOnThirdSlowCommitStillFailsWithoutPublishingOutput) {
    for (const bool speculative : {false, true}) {
        SCOPED_TRACE(speculative);
        auto builder = GenerateStreamBuilder();
        auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));
        stream->generateConfig()->max_new_tokens = 5;
        stream->generateConfig()->is_streaming   = true;
        stream->generate_status_->status.store(StreamState::RUNNING);
        auto processor = makeTimeoutGrammarProcessor();
        ASSERT_TRUE(processor);
        stream->sampling_state_.logits_processors.push_back(processor);
        auto sp_output_buffer    = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_output_buffer->tokens = torch::zeros({1, 2}, torch::kInt32);
        stream->setSPOutputBuffer(sp_output_buffer);
        for (int round = 0; round < 2; ++round) {
            if (speculative) {
                stream->specUpdate({.new_tokens     = torch::full({1, 1}, 'a', torch::kInt32),
                                    .num_new_tokens = 1,
                                    .draft_tokens   = torch::Tensor()});
            } else {
                updateOneToken(stream, 'a');
            }
            ASSERT_FALSE(stream->hasError());
            ASSERT_TRUE(stream->nextOutput(1).ok());
            EXPECT_FALSE(stream->xgrammarUpdateTimedOut());
        }
        if (speculative) {
            // A valid prefix followed by a rejected token must roll back the
            // whole commit, even when this would be the third slow update.
            stream->specUpdate(
                {.new_tokens     = torch::tensor(std::vector<int32_t>{'a', 'b'}, torch::kInt32).reshape({1, 2}),
                 .num_new_tokens = 2,
                 .draft_tokens   = torch::Tensor()});
            EXPECT_EQ(sp_output_buffer->tokens[0][0].item<int32_t>(), 'a');
        } else {
            updateOneToken(stream, 'b');
        }
        ASSERT_TRUE(stream->hasError());
        EXPECT_EQ(stream->statusInfo().code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
        EXPECT_TRUE(stream->hasEvent(StreamEvents::Error));
        EXPECT_FALSE(stream->xgrammarUpdateTimedOut());
        EXPECT_FALSE(processor->updateTimedOut());
        EXPECT_TRUE(processor->isStateful());
        EXPECT_EQ(processor->committedOutputLen(), 2);
        EXPECT_FALSE(stream->hasOutput());
        auto output = stream->nextOutput(1);
        ASSERT_FALSE(output.ok());
        EXPECT_EQ(output.status().code(), ErrorCode::GRAMMAR_PARSER_REJECTED_TOKEN);
    }
}

TEST_F(GenerateStreamTest, mtpProbabilitiesMatchOrdinaryOutputWindows) {
    for (auto mode : {ReturnAllProbsMode::DEFAULT, ReturnAllProbsMode::ORIGINAL}) {
        for (int output_mode = 0; output_mode < 3; ++output_mode) {
            for (int final_count : {3, 4}) {
                auto stream = createMtpProbabilityStream(output_mode == 1, output_mode == 2 ? RoleType::DECODE : RoleType::PDFUSION);
                auto config = stream->generateConfig();
                config->max_new_tokens = 8; config->min_new_tokens = 8;
                config->pd_separation = (output_mode == 2); config->aux_info = false; config->return_all_probs = mode;
                auto expected_tokens = torch::arange(10, 19, torch::kInt32).reshape({1, 9});
                auto expected_probs  = torch::arange(1, 37, torch::kFloat32).reshape({1, 9, 4});
                expected_probs       = expected_probs / expected_probs.sum(-1, true);
                auto staging         = torch::empty({1, 4, 4}, torch::kFloat32);
                int  generated = 0, emitted = 0;
                for (int count : {1, 4, final_count}) {
                    auto probs = staging.narrow(1, 0, count);
                    probs.copy_(expected_probs.narrow(1, generated, count));
                    StreamSpecUpdateInfo update{expected_tokens.narrow(1, generated, count), count, {}, {}, {}};
                    update.all_probs = probs; update.update_remote_generate = false;
                    stream->step(); stream->specUpdate(update); staging.fill_(-1);
                    generated = std::min(generated + count, 8);
                    if (output_mode != 1 && generated < 8 && !(output_mode == 2 && emitted == 0)) {
                        EXPECT_FALSE(stream->hasOutput());
                        continue;
                    }
                    const int frames = output_mode == 1 ? generated - emitted : 1;
                    for (int frame = 0; frame < frames; ++frame) {
                        const int end = output_mode == 1 ? emitted + 1 : generated;
                        auto result = stream->nextOutput(100);
                        ASSERT_TRUE(result.ok()) << result.status().ToString();
                        const auto& output = result.value().generate_outputs.at(0);
                        EXPECT_TRUE(torch::equal(output.output_ids, expected_tokens.narrow(1, emitted, end - emitted)));
                        ASSERT_TRUE(output.aux_info.all_probs.has_value());
                        EXPECT_TRUE(torch::equal(*output.aux_info.all_probs, expected_probs.select(1, end - 1)));
                        EXPECT_EQ(output.finished, end == 8);
                        emitted = end;
                    }
                }
                EXPECT_EQ(emitted, 8);
                EXPECT_FALSE(stream->hasOutput());
            }
        }
    }
}

TEST_F(GenerateStreamTest, mtpUpdateKeepsLastGpuProposalWhenNextProposalIsMissing) {
    auto builder                                             = GenerateStreamBuilder();
    auto stream                                              = builder.createContextStream({1, 2, 3});
    stream->generate_input_->generate_config->max_new_tokens = 10;

    auto sp_output_buffer                = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer->tokens             = torch::tensor({7, -1}, torch::kInt32).reshape({1, 2});
    sp_output_buffer->propose_tokens_gpu = torch::tensor({9}, torch::kInt32).to(torch::kCUDA);
    stream->setSPOutputBuffer(sp_output_buffer);

    StreamSpecUpdateInfo update_info{
        .new_tokens          = torch::tensor({{4}}, torch::kInt32),
        .num_new_tokens      = 1,
        .draft_tokens        = torch::Tensor(),
        .draft_hidden_states = torch::Tensor(),
        .draft_token_probs   = torch::Tensor(),
        .draft_token_gpu     = std::nullopt,
    };
    stream->specUpdate(update_info);

    ASSERT_TRUE(stream->getSPOutputBuffer()->propose_tokens_gpu.defined());
    EXPECT_EQ(stream->getSPOutputBuffer()->propose_tokens_gpu.cpu().item<int32_t>(), 9);
}

TEST_F(GenerateStreamTest, mtpUpdateRefreshesGpuProposalWithMultipleDrafts) {
    auto builder                                             = GenerateStreamBuilder();
    auto stream                                              = builder.createContextStream({1, 2, 3});
    stream->generate_input_->generate_config->max_new_tokens = 10;

    auto sp_output_buffer                = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer->tokens             = torch::tensor({7, -1}, torch::kInt32).reshape({1, 2});
    sp_output_buffer->propose_tokens_gpu = torch::tensor({9}, torch::kInt32).to(torch::kCUDA);
    stream->setSPOutputBuffer(sp_output_buffer);

    auto                 new_gpu_proposal = torch::tensor({11, 12, 13}, torch::kInt32).reshape({1, 3}).to(torch::kCUDA);
    StreamSpecUpdateInfo update_info{
        .new_tokens          = torch::tensor({{4}}, torch::kInt32),
        .num_new_tokens      = 1,
        .draft_tokens        = torch::Tensor(),
        .draft_hidden_states = torch::Tensor(),
        .draft_token_probs   = torch::Tensor(),
        .draft_token_gpu     = new_gpu_proposal,
    };
    stream->specUpdate(update_info);

    const auto& actual = stream->getSPOutputBuffer()->propose_tokens_gpu;
    ASSERT_TRUE(actual.defined());
    EXPECT_EQ(actual.numel(), 3);
    EXPECT_EQ(actual.sizes().vec(), (std::vector<int64_t>{1, 3}));
    EXPECT_TRUE(torch::equal(actual.cpu(), new_gpu_proposal.cpu()));
}

TEST_F(GenerateStreamTest, mtpCpuProposalClearsStaleGpuMirror) {
    auto builder                                             = GenerateStreamBuilder();
    auto stream                                              = builder.createContextStream({1, 2, 3});
    stream->generate_input_->generate_config->max_new_tokens = 10;

    auto sp_output_buffer                = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer->tokens             = torch::tensor({7, -1}, torch::kInt32).reshape({1, 2});
    sp_output_buffer->propose_tokens_gpu = torch::tensor({9}, torch::kInt32).to(torch::kCUDA);
    stream->setSPOutputBuffer(sp_output_buffer);

    StreamSpecUpdateInfo update_info{
        .new_tokens          = torch::tensor({{4}}, torch::kInt32),
        .num_new_tokens      = 1,
        .draft_tokens        = torch::tensor({11}, torch::kInt32),
        .draft_hidden_states = torch::Tensor(),
        .draft_token_probs   = torch::Tensor(),
        .draft_token_gpu     = torch::Tensor(),
    };
    stream->specUpdate(update_info);

    EXPECT_FALSE(stream->getSPOutputBuffer()->propose_tokens_gpu.defined());
    EXPECT_EQ(stream->getSPOutputBuffer()->tokens[0][1].item<int32_t>(), 11);
}

TEST_F(GenerateStreamTest, prefillOnlyValidationPreservesCacheSetting) {
    GenerateConfig config;
    config.max_new_tokens = 0;
    config.reuse_cache    = true;

    EXPECT_NO_THROW(config.validatePrefillOnly());
    EXPECT_TRUE(config.reuse_cache);
}

TEST_F(GenerateStreamTest, promptScoringNormalizesGenerationSettingsDuringConstruction) {
    for (const int initial_max_new_tokens : {0, 7}) {
        SCOPED_TRACE(initial_max_new_tokens);
        auto input                                    = std::make_shared<GenerateInput>();
        input->generate_config                        = std::make_shared<GenerateConfig>();
        input->generate_config->max_new_tokens        = initial_max_new_tokens;
        input->generate_config->return_prompt_logits  = true;
        input->generate_config->is_streaming          = true;
        input->generate_config->reuse_cache           = true;
        input->generate_config->can_use_pd_separation = true;
        input->begin_time_us                          = autil::TimeUtility::currentTimeInMicroSeconds();
        input->input_ids                              = torch::tensor({1, 2, 3}, torch::kInt32);

        ModelConfig model_config;
        model_config.max_seq_len = 2048;
        model_config.vocab_size  = 1024;
        RuntimeConfig   runtime_config;
        ResourceContext resource_context;

        GenerateStreamPtr stream;
        EXPECT_NO_THROW(stream = std::make_shared<NormalGenerateStream>(
                            input, model_config, runtime_config, resource_context, nullptr));
        ASSERT_NE(stream, nullptr);
        EXPECT_EQ(stream->generateConfig()->max_new_tokens, 1);
        EXPECT_TRUE(stream->generateConfig()->return_prompt_logits);
        EXPECT_FALSE(stream->generateConfig()->isPrefillOnly());
        EXPECT_FALSE(stream->generateConfig()->is_streaming);
        EXPECT_FALSE(stream->generateConfig()->reuse_cache);
        EXPECT_FALSE(stream->generateConfig()->can_use_pd_separation);
    }
}

TEST_F(GenerateStreamTest, prefillOnlyValidationRejectsUnsupportedConfigWithoutMutation) {
    struct UnsupportedConfig {
        const char* name;
        void (*set)(GenerateConfig&);
    };
    constexpr UnsupportedConfig fields[] = {
        {"min_new_tokens", +[](GenerateConfig& config) { config.min_new_tokens = 1; }},
        {"num_beams", +[](GenerateConfig& config) { config.num_beams = 2; }},
        {"variable_num_beams", +[](GenerateConfig& config) { config.variable_num_beams = {1}; }},
        {"num_return_sequences", +[](GenerateConfig& config) { config.num_return_sequences = 2; }},
        {"return_logits", +[](GenerateConfig& config) { config.return_logits = true; }},
        {"return_logprobs", +[](GenerateConfig& config) { config.return_logprobs = true; }},
        {"calculate_loss", +[](GenerateConfig& config) { config.calculate_loss = 1; }},
        {"return_softmax_probs", +[](GenerateConfig& config) { config.return_softmax_probs = true; }},
        {"return_all_probs", +[](GenerateConfig& config) { config.return_all_probs = ReturnAllProbsMode::DEFAULT; }},
        {"return_cum_log_probs", +[](GenerateConfig& config) { config.return_cum_log_probs = true; }},
        {"return_hidden_states", +[](GenerateConfig& config) { config.return_hidden_states = true; }},
        {"return_all_hidden_states", +[](GenerateConfig& config) { config.return_all_hidden_states = true; }},
    };
    for (const auto& field : fields) {
        SCOPED_TRACE(field.name);
        GenerateConfig config;
        config.max_new_tokens = 0;
        config.reuse_cache    = true;
        field.set(config);

        try {
            config.validatePrefillOnly();
            FAIL() << field.name << " should be rejected";
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find(field.name), std::string::npos);
        }
        EXPECT_TRUE(config.reuse_cache);
    }
}

TEST_F(GenerateStreamTest, frontendMetricReservationDoesNotBlockOlderTokensOrDrainFutureSamples) {
    auto config                                 = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming           = true;
    config->is_streaming                        = true;
    config->ignore_eos                          = true;
    config->max_new_tokens                      = 3;
    auto                                 stream = GenerateStreamBuilder().createContextStream({1}, config);
    const std::vector<GenerateStreamPtr> streams{stream};
    {
        FrontendMetricsStep<GenerateStreamPtr> first(streams);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
        EXPECT_TRUE(first.publish({0, 0, 1, 100, 100.0}));
    }
    {
        FrontendMetricsStep<GenerateStreamPtr> next(streams);
        auto                                   output = stream->nextOutput(1);
        ASSERT_TRUE(output.ok());
        EXPECT_FALSE(output.value().generate_outputs[0].finished);
        ASSERT_EQ(output.value().frontend_sp_tpot_samples.size(), 1);
        EXPECT_DOUBLE_EQ(output.value().frontend_sp_tpot_samples[0].second, 100.0);
        stream->update({torch::tensor({{3}}, torch::kInt32), 1});
        EXPECT_TRUE(next.publish({0, 0, 1, 200, 200.0}));
    }
    auto next_output = stream->nextOutput(1);
    ASSERT_TRUE(next_output.ok());
    ASSERT_EQ(next_output.value().frontend_sp_tpot_samples.size(), 1);
    EXPECT_EQ(next_output.value().frontend_sp_tpot_samples[0].first, 2);
    EXPECT_EQ(next_output.value().frontend_generate_execute_time_us, 300);
}

TEST_F(GenerateStreamTest, frontendTerminalFrameIncludesCompletedCurrentStepSample) {
    auto config                       = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming = true;
    config->ignore_eos                = true;
    config->max_new_tokens            = 1;
    auto stream                       = GenerateStreamBuilder().createContextStream({1}, config);
    // Executors dispatch only RUNNING streams; GenerateDone remains pending
    // until the scheduler commits it after this step.
    stream->generate_status_->status.store(StreamState::RUNNING);
    const std::vector<GenerateStreamPtr> streams{stream};
    {
        FrontendMetricsStep<GenerateStreamPtr> step(streams);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
        EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
        EXPECT_FALSE(stream->hasOutput());
        auto pending = stream->nextOutput(1);
        ASSERT_FALSE(pending.ok());
        EXPECT_EQ(pending.status().code(), ErrorCode::OUTPUT_QUEUE_NO_UPDATE);
        EXPECT_TRUE(step.publish({0, 0, 4, 100, 25.0}));
    }
    auto output = stream->nextOutput(1);
    ASSERT_TRUE(output.ok());
    EXPECT_TRUE(output.value().generate_outputs[0].finished);
    EXPECT_EQ(output.value().frontend_generate_token_num, 4);
    ASSERT_EQ(output.value().frontend_sp_tpot_samples.size(), 1);
    EXPECT_DOUBLE_EQ(output.value().frontend_sp_tpot_samples[0].second, 25.0);
    EXPECT_FALSE(stream->beginFrontendMetricsStep());
}

TEST_F(GenerateStreamTest, completedFrontendFrameWaitingForMetricsDoesNotTimeout) {
    auto config                       = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming = true;
    config->ignore_eos                = true;
    config->max_new_tokens            = 1;
    config->timeout_ms                = 50;
    auto stream                       = GenerateStreamBuilder().createContextStream({1}, config);
    stream->generate_status_->status.store(StreamState::RUNNING);
    const std::vector<GenerateStreamPtr> streams{stream};
    {
        FrontendMetricsStep<GenerateStreamPtr> step(streams);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
        stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 100 * 1000);
        EXPECT_FALSE(stream->checkTimeoutAndHasError());
        auto pending = stream->nextOutput(1);
        ASSERT_FALSE(pending.ok());
        EXPECT_EQ(pending.status().code(), ErrorCode::OUTPUT_QUEUE_NO_UPDATE);
        EXPECT_TRUE(stream->statusInfo().ok());
        ASSERT_TRUE(step.publish({0, 0, 1, 100, 100.0}));
    }
    auto output = stream->nextOutput(1);
    ASSERT_TRUE(output.ok());
    EXPECT_TRUE(output.value().generate_outputs[0].finished);
    EXPECT_EQ(output.value().frontend_generate_token_num, 1);
    EXPECT_EQ(output.value().frontend_sp_tpot_samples.size(), 1);
}

TEST_F(GenerateStreamTest, frontendOlderMetricFrameDoesNotReleasePendingTerminal) {
    auto config                       = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming = true;
    config->is_streaming              = false;
    config->ignore_eos                = true;
    config->max_new_tokens            = 2;
    auto stream                       = GenerateStreamBuilder().createContextStream({1}, config);
    stream->generate_status_->status.store(StreamState::RUNNING);
    const std::vector<GenerateStreamPtr> streams{stream};
    {
        FrontendMetricsStep<GenerateStreamPtr> first(streams);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
        ASSERT_TRUE(first.publish({0, 0, 1, 100, 100.0}));
    }
    {
        FrontendMetricsStep<GenerateStreamPtr> last(streams);
        stream->update({torch::tensor({{3}}, torch::kInt32), 1});
        EXPECT_TRUE(stream->hasOutput());
        auto previous = stream->nextOutput(1);
        ASSERT_TRUE(previous.ok());
        EXPECT_TRUE(previous.value().frontend_metric_only);
        ASSERT_EQ(previous.value().generate_outputs.size(), 1);
        EXPECT_FALSE(previous.value().generate_outputs[0].finished);
        EXPECT_EQ(previous.value().frontend_generate_token_num, 1);
        ASSERT_EQ(previous.value().frontend_sp_tpot_samples.size(), 1);
        EXPECT_EQ(previous.value().frontend_sp_tpot_samples[0].first, 1);
        EXPECT_DOUBLE_EQ(previous.value().frontend_sp_tpot_samples[0].second, 100.0);

        EXPECT_FALSE(stream->hasOutput());
        auto pending = stream->nextOutput(1);
        ASSERT_FALSE(pending.ok());
        EXPECT_EQ(pending.status().code(), ErrorCode::OUTPUT_QUEUE_NO_UPDATE);
        ASSERT_TRUE(last.publish({0, 0, 4, 100, 25.0}));
    }
    auto terminal = stream->nextOutput(1);
    ASSERT_TRUE(terminal.ok());
    EXPECT_FALSE(terminal.value().frontend_metric_only);
    ASSERT_EQ(terminal.value().generate_outputs.size(), 1);
    EXPECT_TRUE(terminal.value().generate_outputs[0].finished);
    EXPECT_EQ(terminal.value().frontend_generate_token_num, 5);
    ASSERT_EQ(terminal.value().frontend_sp_tpot_samples.size(), 1);
    EXPECT_EQ(terminal.value().frontend_sp_tpot_samples[0].first, 2);
    EXPECT_DOUBLE_EQ(terminal.value().frontend_sp_tpot_samples[0].second, 25.0);
    EXPECT_FALSE(stream->beginFrontendMetricsStep());
}

TEST_F(GenerateStreamTest, frontendMetricOwnerFallsBackAfterErrorAndKeepsFinishedCurrentOwner) {
    auto config                                   = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming             = true;
    config->ignore_eos                            = true;
    config->max_new_tokens                        = 1;
    auto                                 failed   = GenerateStreamBuilder().createContextStream({1}, config);
    auto                                 finished = GenerateStreamBuilder().createContextStream({1}, config);
    const std::vector<GenerateStreamPtr> streams{failed, finished};
    {
        FrontendMetricsStep<GenerateStreamPtr> step(streams);
        failed->reportError(ErrorCode::CANCELLED, "cancelled during executor step");
        finished->update({torch::tensor({{2}}, torch::kInt32), 1});
        auto cancelled = failed->nextOutput(1);
        ASSERT_FALSE(cancelled.ok());
        EXPECT_EQ(cancelled.status().code(), ErrorCode::CANCELLED);
        EXPECT_TRUE(step.publish({0, 0, 7, 350, 50.0}));
    }
    auto output = finished->nextOutput(1);
    ASSERT_TRUE(output.ok());
    EXPECT_TRUE(output.value().generate_outputs[0].finished);
    EXPECT_EQ(output.value().frontend_generate_token_num, 7);
    ASSERT_EQ(output.value().frontend_sp_tpot_samples.size(), 1);
    EXPECT_DOUBLE_EQ(output.value().frontend_sp_tpot_samples[0].second, 50.0);
    EXPECT_FALSE(failed->beginFrontendMetricsStep());
}

TEST_F(GenerateStreamTest, frontendGenerateNumeratorSurvivesZeroExecutionTimeLikeEngineCollector) {
    auto config                                 = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming           = true;
    config->ignore_eos                          = true;
    config->max_new_tokens                      = 1;
    auto                                 stream = GenerateStreamBuilder().createContextStream({1}, config);
    const std::vector<GenerateStreamPtr> streams{stream};
    {
        FrontendMetricsStep<GenerateStreamPtr> step(streams);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
        EXPECT_TRUE(step.publish({3, 4, 7, 0, std::nullopt}));
    }
    auto output = stream->nextOutput(1);
    ASSERT_TRUE(output.ok());
    EXPECT_EQ(output.value().frontend_generate_token_num, 7);
    EXPECT_FALSE(output.value().frontend_context_token_num.has_value());
    EXPECT_FALSE(output.value().frontend_context_token_num_with_cache.has_value());
    EXPECT_FALSE(output.value().frontend_generate_execute_time_us.has_value());
}

TEST_F(GenerateStreamTest, frontendMetricReservationReleasesTerminalOnExecutorException) {
    auto config                                 = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming           = true;
    config->ignore_eos                          = true;
    config->max_new_tokens                      = 1;
    auto                                 stream = GenerateStreamBuilder().createContextStream({1}, config);
    const std::vector<GenerateStreamPtr> streams{stream};
    try {
        FrontendMetricsStep<GenerateStreamPtr> step(streams);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
        throw std::runtime_error("executor failure");
    } catch (const std::runtime_error&) {}
    auto output = stream->nextOutput(1);
    ASSERT_TRUE(output.ok());
    EXPECT_TRUE(output.value().generate_outputs[0].finished);
    EXPECT_TRUE(output.value().frontend_sp_tpot_samples.empty());
}

TEST_F(GenerateStreamTest, testFrontendMetricKeepsIndependentReturnSequenceLengthsWithoutChangingAuxInfo) {
    auto config                       = std::make_shared<GenerateConfig>();
    config->aux_info                  = true;
    config->ignore_eos                = true;
    config->is_streaming              = false;
    config->frontend_metric_streaming = true;
    config->num_return_sequences      = 2;
    config->stop_words_list           = {{7}};
    auto stream                       = GenerateStreamBuilder().createContextStream({1, 2}, config);

    stream->update({torch::tensor({{7}, {8}}, torch::kInt32), 1});
    auto metric_output = stream->nextOutput();
    ASSERT_TRUE(metric_output.ok());
    EXPECT_TRUE(metric_output.value().frontend_metric_only);
    stream->update({torch::tensor({{0}, {7}}, torch::kInt32), 1});

    auto output = stream->nextOutput();
    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs.size(), 2);
    const auto& first  = output.value().generate_outputs[0];
    const auto& second = output.value().generate_outputs[1];
    EXPECT_TRUE(first.finished);
    EXPECT_TRUE(second.finished);
    EXPECT_EQ(first.aux_info.output_len, 2);
    EXPECT_EQ(second.aux_info.output_len, 2);
    ASSERT_TRUE(output.value().frontend_output_len.has_value());
    EXPECT_EQ(output.value().frontend_output_len.value(), 3);
}

TEST_F(GenerateStreamTest, testFrontendFullInputLengthDoesNotChangePublicAuxInfo) {
    auto config                       = std::make_shared<GenerateConfig>();
    config->aux_info                  = true;
    config->ignore_eos                = true;
    config->frontend_metric_streaming = true;
    config->max_new_tokens            = 1;
    auto stream = GenerateStreamBuilder().createContextStream({10, 11, 12, 13}, config, /*prefix_length=*/2);

    stream->update({torch::tensor({{20}}, torch::kInt32), 1});
    auto output = stream->nextOutput();

    ASSERT_TRUE(output.ok());
    ASSERT_EQ(output.value().generate_outputs.size(), 1);
    EXPECT_EQ(output.value().generate_outputs[0].aux_info.input_len, 2);
    ASSERT_TRUE(output.value().frontend_input_len.has_value());
    EXPECT_EQ(output.value().frontend_input_len.value(), 4);
    ASSERT_TRUE(output.value().frontend_output_len.has_value());
    EXPECT_EQ(output.value().frontend_output_len.value(), 1);
}

TEST_F(GenerateStreamTest, testFrontendContextCountersAccumulateOnStream) {
    auto stream = GenerateStreamBuilder().createContextStream({1, 2, 3});

    stream->addFrontendContextExecuteMetrics(
        /*execute_time_us=*/25, /*context_token_num=*/2, /*context_token_num_with_cache=*/3);

    EXPECT_EQ(stream->frontendContextTokenNum(), 2);
    EXPECT_EQ(stream->frontendContextTokenNumWithCache(), 3);
    EXPECT_EQ(stream->frontendContextExecuteTimeUs(), 25);
    EXPECT_EQ(stream->frontendContextExecuteTimeWithCacheUs(), 25);
}

TEST_F(GenerateStreamTest, testSlowNonStreamingMetricConsumerDoesNotFillBusinessOutputQueue) {
    constexpr int kOutputLength       = 1100;
    auto          config              = std::make_shared<GenerateConfig>();
    config->aux_info                  = true;
    config->ignore_eos                = true;
    config->is_streaming              = false;
    config->frontend_metric_streaming = true;
    config->max_new_tokens            = kOutputLength;
    auto stream                       = GenerateStreamBuilder().createContextStream({1}, config);

    for (int i = 0; i < kOutputLength; ++i) {
        stream->addFrontendGenerateExecuteMetrics(/*execute_time_us=*/10, /*generate_token_num=*/1);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
    }

    ASSERT_FALSE(stream->hasError());
    auto metric_output = stream->nextOutput();
    ASSERT_TRUE(metric_output.ok());
    EXPECT_TRUE(metric_output.value().frontend_metric_only);
    // Output lengths belong to the coalesced nonterminal frame, while execution
    // counters take the latest completed snapshot when the consumer reads it.
    EXPECT_EQ(metric_output.value().frontend_output_len.value(), kOutputLength - 1);
    EXPECT_EQ(metric_output.value().generate_outputs[0].aux_info.output_len, kOutputLength - 1);
    EXPECT_EQ(metric_output.value().frontend_generate_token_num.value(), kOutputLength);

    auto final_output = stream->nextOutput();
    ASSERT_TRUE(final_output.ok());
    EXPECT_FALSE(final_output.value().frontend_metric_only);
    EXPECT_EQ(final_output.value().generate_outputs[0].aux_info.output_len, kOutputLength);
    EXPECT_EQ(final_output.value().frontend_generate_token_num.value(), kOutputLength);
    EXPECT_FALSE(stream->hasError());
}

TEST_F(GenerateStreamTest, testCancelledNonStreamingRequestPreservesTerminalErrorPrecedence) {
    constexpr int kExecutedSteps      = 5;
    auto          config              = std::make_shared<GenerateConfig>();
    config->aux_info                  = true;
    config->ignore_eos                = true;
    config->is_streaming              = false;
    config->frontend_metric_streaming = true;
    config->max_new_tokens            = 100;
    auto stream                       = GenerateStreamBuilder().createContextStream({1}, config);

    for (int i = 0; i < kExecutedSteps; ++i) {
        stream->addFrontendGenerateExecuteMetrics(/*execute_time_us=*/10, /*generate_token_num=*/1);
        stream->update({torch::tensor({{2}}, torch::kInt32), 1});
    }
    stream->reportError(ErrorCode::CANCELLED, "cancelled by test");

    auto output = stream->nextOutput();
    ASSERT_FALSE(output.ok());
    EXPECT_EQ(output.status().code(), ErrorCode::CANCELLED);
}

TEST_F(GenerateStreamTest, testGenerateStreamReuseCacheMethod) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createContextStream({1, 2, 3, 4, 5, 6});

    // default true
    ASSERT_TRUE(stream->reuseCache());

    // flip to false and verify
    stream->generate_input_->generate_config->reuse_cache = false;
    ASSERT_FALSE(stream->reuseCache());

    // flip back to true and verify
    stream->generate_input_->generate_config->reuse_cache = true;
    ASSERT_TRUE(stream->reuseCache());

    // prefill-only disables effective reuse without mutating the requested setting
    stream->generate_input_->generate_config->max_new_tokens = 0;
    ASSERT_TRUE(stream->generate_input_->generate_config->reuse_cache);
    ASSERT_FALSE(stream->reuseCache());

    // the same config object restores effective reuse for positive generation
    stream->generate_input_->generate_config->max_new_tokens = 1;
    ASSERT_TRUE(stream->reuseCache());
}

TEST_F(GenerateStreamTest, zeroWaitTimeoutBlocksUntilOutputIsPublished) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    std::promise<void> consumer_started;
    auto               consumer_ready = consumer_started.get_future();
    auto               consumer       = std::async(std::launch::async, [stream, &consumer_started] {
        consumer_started.set_value();
        return stream->nextOutput(0);
    });
    consumer_ready.get();

    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        GenerateOutputs             outputs;
        outputs.request_id = 123;
        stream->enqueueGenerateOutput(std::move(outputs));
    }

    waitForConsumer(consumer, stream);
    auto result = consumer.get();
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().request_id, 123);
}

TEST_F(GenerateStreamTest, outputPublishedBeforeConsumerWaitIsObserved) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    GenerateOutputs outputs;
    outputs.request_id = 321;
    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        stream->enqueueGenerateOutput(std::move(outputs));
    }

    auto result = stream->nextOutput(1);
    ASSERT_TRUE(result.ok());
    EXPECT_EQ(result.value().request_id, 321);
}

TEST_F(GenerateStreamTest, RejectedUnenqueuedStreamFinishesWithoutLosingOriginalError) {
    GenerateStreamBuilder builder;
    auto stream = builder.createContextStream({1, 2, 3});
    ASSERT_EQ(stream->getStatus(), StreamState::WAITING);
    stream->reportError(ErrorCode::INVALID_PARAMS, "rejected before enqueue");
    ASSERT_TRUE(stream->finishWithoutGenerate());
    EXPECT_EQ(stream->getStatus(), StreamState::FINISHED);
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::INVALID_PARAMS);
    EXPECT_FALSE(stream->hasEvent(StreamEvents::GenerateDone));
}

TEST_F(GenerateStreamTest, UnenqueuedCompletionCannotFinishSchedulerOwnedRunningStream) {
    GenerateStreamBuilder builder;
    auto stream = builder.createContextStream({1, 2, 3});
    stream->generate_status_->status.store(StreamState::RUNNING);
    EXPECT_FALSE(stream->finishWithoutGenerate());
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
}

TEST_F(GenerateStreamTest, pendingCompletionIsConsumerVisibleBeforeSchedulerCommit) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createComplexContextStream({1, 2, 3}));
    stream->setNeedReleaseResource(true);
    stream->generate_status_->status.store(StreamState::RUNNING);

    std::promise<void> consumer_started;
    auto               consumer_ready = consumer_started.get_future();
    auto               consumer       = std::async(std::launch::async, [stream, &consumer_started] {
        consumer_started.set_value();
        return stream->nextOutput();
    });
    consumer_ready.get();

    stream->reportEvent(StreamEvents::GenerateDone);
    waitForConsumer(consumer, stream);
    auto finished_result = consumer.get();
    ASSERT_FALSE(finished_result.ok());
    EXPECT_EQ(finished_result.status().code(), ErrorCode::FINISHED);

    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
    EXPECT_FALSE(stream->stream_cache_resource_->isResourceReleased());

    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    EXPECT_TRUE(stream->stream_cache_resource_->isResourceReleased());
}

TEST_F(GenerateStreamTest, finishOrCancelPreservesPendingSuccessfulCompletion) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createComplexContextStream({1, 2, 3}));
    stream->setNeedReleaseResource(true);
    stream->generate_status_->status.store(StreamState::RUNNING);
    stream->reportEvent(StreamEvents::GenerateDone);

    std::promise<void> stop_started;
    auto               stop_ready  = stop_started.get_future();
    auto               stop_result = std::async(std::launch::async, [stream, &stop_started] {
        stop_started.set_value();
        return stream->finishOrCancel(1000, "cancel stream");
    });
    stop_ready.get();
    EXPECT_EQ(stop_result.wait_for(std::chrono::milliseconds(10)), std::future_status::timeout);
    EXPECT_FALSE(stream->hasError());

    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    EXPECT_TRUE(stop_result.get());
    EXPECT_FALSE(stream->hasError());
    EXPECT_TRUE(stream->stream_cache_resource_->isResourceReleased());
}

TEST_F(GenerateStreamTest, finishOrCancelCancelsIncompleteStreamAndWaitsForCommit) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createComplexContextStream({1, 2, 3}));
    stream->setNeedReleaseResource(true);
    stream->generate_status_->status.store(StreamState::RUNNING);

    std::promise<void> stop_started;
    auto               stop_ready  = stop_started.get_future();
    auto               stop_result = std::async(std::launch::async, [stream, &stop_started] {
        stop_started.set_value();
        return stream->finishOrCancel(1000, "client closed");
    });
    stop_ready.get();
    for (int i = 0; i < 100 && !stream->hasError(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE(stream->hasError());
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);

    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    EXPECT_TRUE(stop_result.get());
    EXPECT_TRUE(stream->stream_cache_resource_->isResourceReleased());
}

TEST_F(GenerateStreamTest, nextOutputDrainsFinalOutputBeforeCompletion) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));
    stream->generate_status_->status.store(StreamState::RUNNING);

    GenerateOutputs outputs;
    outputs.request_id = 456;
    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        stream->enqueueGenerateOutput(std::move(outputs));
        stream->reportEventWithoutLock(StreamEvents::GenerateDone);
    }

    auto output_result = stream->nextOutput();
    ASSERT_TRUE(output_result.ok());
    EXPECT_EQ(output_result.value().request_id, 456);

    auto finished_result = stream->nextOutput();
    ASSERT_FALSE(finished_result.ok());
    EXPECT_EQ(finished_result.status().code(), ErrorCode::FINISHED);

    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
}

TEST_F(GenerateStreamTest, consumerWaitWakesOnError) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    std::promise<void> consumer_started;
    auto               consumer_ready = consumer_started.get_future();
    auto               consumer       = std::async(std::launch::async, [stream, &consumer_started] {
        consumer_started.set_value();
        return stream->nextOutput();
    });
    consumer_ready.get();
    stream->reportError(ErrorCode::CANCELLED, "cancelled");

    waitForConsumer(consumer, stream);
    auto result = consumer.get();
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::CANCELLED);
}

TEST_F(GenerateStreamTest, errorTakesPrecedenceOverQueuedOutput) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    GenerateOutputs outputs;
    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        stream->enqueueGenerateOutput(std::move(outputs));
        stream->reportEventWithoutLock(StreamEvents::Error, ErrorCode::CANCELLED, "cancelled");
    }

    auto result = stream->nextOutput();
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::CANCELLED);
    EXPECT_TRUE(stream->hasOutput());
}

TEST_F(GenerateStreamTest, outputQueueCapacityReportsFullWithoutDeadlock) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        for (size_t output = 0; output < stream->kOutputCapacity; ++output) {
            GenerateOutputs generate_outputs;
            generate_outputs.request_id = output;
            stream->enqueueGenerateOutput(std::move(generate_outputs));
        }
        EXPECT_EQ(stream->generate_outputs_.size(), stream->kOutputCapacity);

        GenerateOutputs overflow_output;
        overflow_output.request_id = stream->kOutputCapacity;
        stream->enqueueGenerateOutput(std::move(overflow_output));
        EXPECT_EQ(stream->generate_outputs_.size(), stream->kOutputCapacity);
    }

    const auto result = stream->nextOutput();
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::OUTPUT_QUEUE_FULL);
    EXPECT_EQ(stream->getStatus(), StreamState::WAITING);
}

TEST_F(GenerateStreamTest, consumerWaitWakesOnPrefillHandoffReady) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    std::promise<void> consumer_started;
    auto               consumer_ready = consumer_started.get_future();
    auto               consumer       = std::async(std::launch::async, [stream, &consumer_started] {
        consumer_started.set_value();
        return stream->nextOutput();
    });
    consumer_ready.get();
    stream->reportEvent(StreamEvents::PrefillHandoffReady);

    waitForConsumer(consumer, stream);
    auto result = consumer.get();
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::FINISHED);
    EXPECT_NE(stream->getStatus(), StreamState::FINISHED);
}

TEST_F(GenerateStreamTest, PDDecodePublishesHandoffOnceThenHonorsStreamingMode) {
    autil::EnvGuard real_outputs("PERF_TEST", "0");
    for (bool streaming : {false, true}) {
        SCOPED_TRACE(streaming);
        GenerateStreamBuilder builder;
        auto stream = std::dynamic_pointer_cast<NormalGenerateStream>(
            builder.createComplexContextStream({1, 2, 3}, RoleType::DECODE));
        stream->generateConfig()->pd_separation = true;
        stream->generateConfig()->is_streaming = streaming;
        stream->generateConfig()->max_new_tokens = 3;
        stream->generateConfig()->aux_info = true;
        stream->generate_status_->status.store(StreamState::RUNNING);
        const auto update = [&](int token, bool handoff) {
            stream->step();
            stream->update({.new_tokens = torch::full({2, 1}, token, torch::kInt32),
                            .num_new_tokens = 1,
                            .update_remote_generate = !handoff});
        };
        update(42, true);
        ASSERT_TRUE(stream->hasOutput());
        auto first = stream->nextOutput(1);
        ASSERT_TRUE(first.ok());
        ASSERT_EQ(first.value().generate_outputs.size(), 2u);
        EXPECT_EQ(first.value().generate_outputs[0].aux_info.step_output_len, 1);
        update(43, false);
        EXPECT_EQ(stream->hasOutput(), streaming);
        if (streaming) {
            auto middle = stream->nextOutput(1);
            ASSERT_TRUE(middle.ok());
            EXPECT_EQ(middle.value().generate_outputs[0].aux_info.step_output_len, 1);
        }
        update(44, false);
        auto last = stream->nextOutput(1);
        ASSERT_TRUE(last.ok());
        const auto& output = last.value().generate_outputs[0];
        EXPECT_TRUE(output.finished);
        EXPECT_EQ(output.aux_info.output_len, 3);
        EXPECT_EQ(output.aux_info.step_output_len, streaming ? 1 : 2);
        EXPECT_EQ(output.output_ids.size(1), streaming ? 1 : 2);
        EXPECT_EQ(output.output_ids[0][output.output_ids.size(1) - 1].item<int32_t>(), 44);
    }
}

TEST_F(GenerateStreamTest, PrefillMissingPromptLossDoesNotPublishHandoff) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(
        builder.createComplexContextStream({1, 2, 3}, RoleType::PREFILL));
    stream->generateConfig()->num_return_sequences = 1;
    stream->generateConfig()->pd_separation        = true;
    stream->generateConfig()->calculate_loss       = 2;
    stream->generate_status_->status.store(StreamState::RUNNING);

    stream->update({.new_tokens = torch::tensor({{42}}, torch::kInt32), .num_new_tokens = 1});

    EXPECT_FALSE(stream->hasEvent(StreamEvents::PrefillHandoffReady));
    const auto result = stream->nextOutput(1);
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::EXECUTION_EXCEPTION);
}

TEST_F(GenerateStreamTest, pdUpdatePublishesOutputBeforeRemoteHandoffCompletion) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createComplexContextStream({1, 2, 3}, RoleType::PREFILL));
    stream->generateConfig()->num_return_sequences = 1;
    stream->generateConfig()->pd_separation        = true;
    stream->generate_status_->status.store(StreamState::RUNNING);

    const auto new_tokens = torch::tensor({{42}}, torch::kInt32);
    stream->update({new_tokens,
                    1,
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    torch::Tensor(),
                    true,
                    false});

    ASSERT_TRUE(stream->hasEvent(StreamEvents::PrefillHandoffReady));
    auto output_result = stream->nextOutput();
    ASSERT_TRUE(output_result.ok());
    ASSERT_EQ(output_result.value().generate_outputs.size(), 1);
    EXPECT_EQ(output_result.value().generate_outputs[0].output_ids.item<int>(), 42);

    auto finished_result = stream->nextOutput();
    ASSERT_FALSE(finished_result.ok());
    EXPECT_EQ(finished_result.status().code(), ErrorCode::FINISHED);
    EXPECT_EQ(stream->getStatus(), StreamState::RUNNING);
}

TEST_F(GenerateStreamTest, expiredConsumerDeadlineReportsTimeout) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));
    stream->generateConfig()->timeout_ms = 50;
    stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 100 * 1000);

    auto result = stream->nextOutput();
    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::GENERATE_TIMEOUT);
}

TEST_F(GenerateStreamTest, positiveWaitTimeoutReturnsNoUpdateWithoutChangingStreamState) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    auto result = stream->nextOutput(1);

    ASSERT_FALSE(result.ok());
    EXPECT_EQ(result.status().code(), ErrorCode::OUTPUT_QUEUE_NO_UPDATE);
    EXPECT_TRUE(stream->statusInfo().ok());
    EXPECT_EQ(stream->getStatus(), StreamState::WAITING);
}

TEST_F(GenerateStreamTest, queuedOutputWinsOverExpiredDeadline) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));
    stream->generateConfig()->timeout_ms = 20;
    stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 40 * 1000);

    GenerateOutputs outputs;
    outputs.request_id = 789;
    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        stream->enqueueGenerateOutput(std::move(outputs));
    }

    auto output_result = stream->nextOutput();
    ASSERT_TRUE(output_result.ok());
    EXPECT_EQ(output_result.value().request_id, 789);

    const auto timeout_result = stream->nextOutput();
    ASSERT_FALSE(timeout_result.ok());
    EXPECT_EQ(timeout_result.status().code(), ErrorCode::GENERATE_TIMEOUT);
}

TEST_F(GenerateStreamTest, checkTimeoutAndHasErrorDoesNotAdvanceWaitingStream) {
    const struct {
        const char* name;
        int64_t     timeout_ms;
        int64_t     elapsed_ms;
        bool        has_existing_error;
        ErrorCode   expected_error;
    } cases[] = {
        {"disabled", 0, 100, false, ErrorCode::NONE_ERROR},
        {"not expired", 60000, 0, false, ErrorCode::NONE_ERROR},
        {"expired", 10, 100, false, ErrorCode::GENERATE_TIMEOUT},
        {"existing error", 10, 100, true, ErrorCode::CANCELLED},
    };
    auto builder = GenerateStreamBuilder();
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        auto stream                          = builder.createContextStream({1, 2, 3});
        stream->generateConfig()->timeout_ms = test_case.timeout_ms;
        stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - test_case.elapsed_ms * 1000);
        stream->reportEvent(StreamEvents::CanRun);
        if (test_case.has_existing_error) {
            stream->reportError(ErrorCode::CANCELLED, "cancelled before timeout maintenance");
        }

        EXPECT_EQ(stream->checkTimeoutAndHasError(), test_case.expected_error != ErrorCode::NONE_ERROR);
        EXPECT_EQ(stream->statusInfo().code(), test_case.expected_error);
        EXPECT_EQ(stream->getStatus(), StreamState::WAITING);
        EXPECT_TRUE(stream->hasEvent(StreamEvents::CanRun));
        EXPECT_FALSE(stream->hasEvent(StreamEvents::LoadInitiated));
        EXPECT_FALSE(stream->getTimeInfo().running_started);
        if (test_case.has_existing_error) {
            EXPECT_EQ(stream->stopReason(), "cancelled before timeout maintenance");
        }
    }
}

TEST_F(GenerateStreamTest, schedulerTimeoutDoesNotOverrideQueuedOutput) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));
    stream->generateConfig()->timeout_ms = 10;
    stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 20 * 1000);

    GenerateOutputs outputs;
    outputs.request_id = 901;
    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        stream->enqueueGenerateOutput(std::move(outputs));
    }
    EXPECT_FALSE(stream->checkTimeoutAndHasError());
    EXPECT_EQ(stream->moveToNext(), StreamState::WAITING);
    EXPECT_TRUE(stream->statusInfo().ok());

    auto output_result = stream->nextOutput();
    ASSERT_TRUE(output_result.ok());
    EXPECT_EQ(output_result.value().request_id, 901);
}

TEST_F(GenerateStreamTest, schedulerTimeoutDoesNotOverridePendingCompletion) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createComplexContextStream({1, 2, 3}));
    stream->setNeedReleaseResource(true);
    stream->generate_status_->status.store(StreamState::RUNNING);
    stream->generateConfig()->timeout_ms = 10;
    stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 20 * 1000);

    stream->reportEvent(StreamEvents::GenerateDone);

    EXPECT_FALSE(stream->checkTimeoutAndHasError());
    EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
    EXPECT_TRUE(stream->statusInfo().ok());

    auto finished_result = stream->nextOutput();
    ASSERT_FALSE(finished_result.ok());
    EXPECT_EQ(finished_result.status().code(), ErrorCode::FINISHED);
}

TEST_F(GenerateStreamTest, schedulerTimeoutDoesNotOverrideRemoteHandoff) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));
    stream->generateConfig()->timeout_ms = 10;
    stream->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 20 * 1000);

    stream->reportEvent(StreamEvents::PrefillHandoffReady);

    EXPECT_FALSE(stream->checkTimeoutAndHasError());
    EXPECT_EQ(stream->moveToNext(), StreamState::WAITING);
    EXPECT_TRUE(stream->statusInfo().ok());

    auto finished_result = stream->nextOutput();
    ASSERT_FALSE(finished_result.ok());
    EXPECT_EQ(finished_result.status().code(), ErrorCode::FINISHED);
}

TEST_F(GenerateStreamTest, singleProducerConsumerPreservesOutputOrder) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    constexpr size_t output_count = 200;
    auto             consumer     = std::async(std::launch::async, [stream] {
        std::vector<int64_t> request_ids;
        request_ids.reserve(output_count);
        for (size_t output = 0; output < output_count; ++output) {
            auto result = stream->nextOutput();
            if (!result.ok()) {
                return std::vector<int64_t>{};
            }
            request_ids.push_back(result.value().request_id);
        }
        return request_ids;
    });

    for (size_t output = 0; output < output_count; ++output) {
        GenerateOutputs generate_outputs;
        generate_outputs.request_id = output;
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        stream->enqueueGenerateOutput(std::move(generate_outputs));
    }

    waitForConsumer(consumer, stream);
    const auto request_ids = consumer.get();
    ASSERT_EQ(request_ids.size(), output_count);
    for (size_t output = 0; output < output_count; ++output) {
        EXPECT_EQ(request_ids[output], output);
    }
    EXPECT_TRUE(stream->statusInfo().ok());
}

TEST_F(GenerateStreamTest, publicReadinessReaderIsSafeDuringPublication) {
    auto builder = GenerateStreamBuilder();
    auto stream  = std::dynamic_pointer_cast<NormalGenerateStream>(builder.createContextStream({1, 2, 3}));

    std::promise<void> start;
    auto               start_signal = start.get_future().share();
    auto               reader       = std::async(std::launch::async, [stream, start_signal] {
        start_signal.wait();
        for (size_t iteration = 0; iteration < 2000; ++iteration) {
            static_cast<void>(stream->hasError());
            static_cast<void>(stream->isActive());
            static_cast<void>(stream->hasEvent(StreamEvents::GenerateDone));
            static_cast<void>(stream->hasOutput());
        }
    });

    auto publisher = std::async(std::launch::async, [stream, start_signal] {
        start_signal.wait();
        for (size_t output = 0; output < 200; ++output) {
            GenerateOutputs generate_outputs;
            generate_outputs.request_id = output;
            std::lock_guard<std::mutex> lock(*stream->mutex_);
            stream->enqueueGenerateOutput(std::move(generate_outputs));
        }
        stream->reportEvent(StreamEvents::GenerateDone);
        stream->reportError(ErrorCode::CANCELLED, "cancelled");
    });

    start.set_value();
    waitForConsumer(reader, stream);
    waitForConsumer(publisher, stream);
    reader.get();
    publisher.get();

    EXPECT_TRUE(stream->hasOutput());
    EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
    EXPECT_EQ(stream->statusInfo().code(), ErrorCode::CANCELLED);
}

TEST_F(GenerateStreamTest, testSpeculativeNextStepLimitUsesGreaterConfiguredAndAsyncReserve) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "1");
    auto            builder                  = GenerateStreamBuilder();
    auto            stream                   = builder.createContextStream({1, 2, 3, 4, 5, 6});
    stream->generateConfig()->max_new_tokens = 2048;

    auto sp_output_buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_output_buffer->propose_step = 3;
    stream->setSPOutputBuffer(sp_output_buffer);

    // The configured DSpark reserve can exceed async's 2 * gamma + 1 reserve.
    stream->setReserveStep(9);
    EXPECT_EQ(stream->nextStepSeqLengthLimit(), 2039u);
    EXPECT_EQ(stream->maxTokenNum(), 2048u);

    // Conversely, a smaller configured reserve must not reduce async's dynamic
    // seven-token window for gamma=3.
    stream->setReserveStep(4);
    EXPECT_EQ(stream->nextStepSeqLengthLimit(), 2041u);
    EXPECT_EQ(stream->maxTokenNum(), 2048u);

    /** The async reserve can exceed INT_MAX before it saturates the remaining sequence length to zero. */
    sp_output_buffer->propose_step = std::numeric_limits<int>::max() - 1;
    EXPECT_EQ(stream->nextStepSeqLengthLimit(), 0u);
    EXPECT_EQ(stream->maxTokenNum(), 2048u);
}

TEST_F(GenerateStreamTest, speculativeCommitCrossesNextRoundLimitAndCapsProcessorAndKvAtRequestLimit) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    auto            builder           = GenerateStreamBuilder();
    builder.model_config_.max_seq_len = 16;
    const auto      cache_config      = test::makeSimpleHybridMhaCacheConfig(4, 9, 2, DataType::TYPE_FP16);
    ResourceContext resources;
    resources.cache_manager = std::make_shared<KVCacheManager>(cache_config);
    for (const int max_new_tokens : {2, 32}) {
        SCOPED_TRACE(max_new_tokens);
        auto stream = builder.createContextStream(std::vector<int>(6, 1), resources);
        stream->setReserveStep(9);
        stream->generateConfig()->max_new_tokens = max_new_tokens;
        stream->generate_status_->status.store(StreamState::RUNNING);
        stream->fakeInitKVBlock(8);
        for (const auto& group : cache_config.topology().groups()) {
            stream->kvCacheMutable().mutableBlockIds(0, group.tag).assign({1, 2, 3, 4, 5, 6, 7, 8});
        }
        auto processor                            = std::make_shared<StreamCommitRecordingProcessor>();
        stream->sampling_state_.logits_processors = {processor};
        auto buffer                               = std::make_shared<SpeculativeExecutorStreamOutput>();
        buffer->propose_step                      = 3;
        buffer->tokens                            = torch::zeros({1, 4}, torch::kInt32);
        stream->setSPOutputBuffer(buffer);
        EXPECT_EQ(stream->nextStepSeqLengthLimit(), 7u);
        EXPECT_EQ(stream->maxTokenNum(), max_new_tokens == 2 ? 8u : 16u);
        EXPECT_FALSE(stream->needFinish());

        StreamSpecUpdateInfo update_info{torch::tensor({{2, 3, 4, 5}}, torch::kInt32),
                                         4,
                                         torch::tensor({6, 7, 8}, torch::kInt32),
                                         torch::Tensor(),
                                         torch::Tensor()};
        update_info.speculative_propose_step = 3;
        update_info.accepted_draft_tokens    = 3;
        stream->specUpdate(update_info);

        EXPECT_TRUE(stream->statusInfo().ok()) << stream->statusInfo().ToString();
        EXPECT_EQ(stream->seqLength(), max_new_tokens == 2 ? 8 : 10);
        EXPECT_EQ(processor->committed_tokens,
                  max_new_tokens == 2 ? (std::vector<int32_t>{2, 3}) : (std::vector<int32_t>{2, 3, 4, 5}));
        EXPECT_EQ(stream->getProposeToken(),
                  max_new_tokens == 2 ? (std::vector<int>{3, 6, 7, 8}) : (std::vector<int>{5, 6, 7, 8}));
        EXPECT_EQ(stream->speculativeAcceptedTokensPerPos(), (std::vector<int32_t>{1, 1, 1}));
        /** Linear KV swaps must follow the committed prefix after request truncation. */
        for (const auto& group : cache_config.topology().groups()) {
            EXPECT_EQ(stream->kvCache().blocks(0, group.tag),
                      group.policy.group_type == CacheGroupType::LINEAR && max_new_tokens == 32 ?
                          (BlockIndicesType{1, 2, 3, 4, 6, 5, 7, 8}) :
                          (BlockIndicesType{1, 2, 3, 4, 5, 6, 7, 8}));
        }
        EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
        EXPECT_TRUE(stream->needFinish());
    }
}

TEST_F(GenerateStreamTest, ppCommitClipsToRequestAndModelCaps) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    for (const int max_new_tokens : {1, 32}) {
        auto stream = GenerateStreamBuilder().createContextStream(std::vector<int>(2046, 1));
        stream->setReserveStep(0);
        stream->generate_input_->generate_config->max_new_tokens = max_new_tokens;
        stream->update({torch::tensor({{2, 3, 4}}, torch::kInt32), 3}, false);
        EXPECT_EQ(stream->seqLength(), max_new_tokens == 1 ? 2047 : 2048);
        EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
    }
}

TEST_F(GenerateStreamTest, intMaxRequestCapsCommitLimitAndCommitsOnlyProvidedToken) {
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    const int       int_max = std::numeric_limits<int>::max();
    for (const int input_length : {1, 3}) {
        for (const int max_new_tokens : {int_max - input_length, int_max - input_length + 1, int_max}) {
            SCOPED_TRACE(testing::Message()
                         << "input_length=" << input_length << ", max_new_tokens=" << max_new_tokens);
            auto stream = GenerateStreamBuilder().createContextStream(std::vector<int>(input_length, 1));
            stream->generateConfig()->max_new_tokens = max_new_tokens;
            ASSERT_EQ(stream->maxTokenNum(), stream->maxSeqLen());
            ASSERT_EQ(stream->nextStepSeqLengthLimit(), stream->maxSeqLen());

            stream->update({torch::tensor({{4}}, torch::kInt32), 1});
            ASSERT_TRUE(stream->statusInfo().ok()) << stream->statusInfo().ToString();
            EXPECT_EQ(stream->seqLength(), input_length + 1);
            EXPECT_EQ(stream->completeTokenIds()[0][input_length].item<int>(), 4);
        }
    }
}

TEST_F(GenerateStreamTest, commitLimitAppliesBeforeEnqueueAndReserveSaturates) {
    auto stream = GenerateStreamBuilder().createContextStream({1, 2, 3});
    stream->setReserveStep(2049);
    stream->generate_input_->generate_config->max_new_tokens = 10;
    EXPECT_EQ(stream->nextStepSeqLengthLimit(), 0u);
    EXPECT_EQ(stream->maxTokenNum(), 13u);
    /** Decode RPC commits its handoff token through ordinary update before enqueue. */
    stream->update({torch::tensor({{4}}, torch::kInt32), 1});
    EXPECT_EQ(stream->seqLength(), 4);
    EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
}

TEST_F(GenerateStreamTest, lengthCompletionStillTrimsEosAndStopWordsAcrossUpdatePaths) {
    enum class UpdatePath {
        Normal,
        Speculative,
        Pipeline
    };
    autil::EnvGuard stream_async("RTP_LLM_STREAM_ASYNC", "0");
    auto            builder           = GenerateStreamBuilder();
    builder.model_config_.max_seq_len = 16;
    ResourceContext resources;
    resources.cache_manager = std::make_shared<KVCacheManager>(builder.init_config());
    for (const auto path : {UpdatePath::Normal, UpdatePath::Speculative, UpdatePath::Pipeline}) {
        for (const bool stop_words : {false, true}) {
            for (const int reserve : {0, 9}) {
                for (const int max_new_tokens : {3, 32}) {
                    SCOPED_TRACE(::testing::Message()
                                 << "path=" << static_cast<int>(path) << ", stop_words=" << stop_words
                                 << ", reserve=" << reserve << ", max_new_tokens=" << max_new_tokens);
                    builder.model_config_.special_tokens.eos_token_id = stop_words ? 1023 : 3;
                    auto stream = builder.createContextStream(std::vector<int>(6, 1), resources);
                    stream->setReserveStep(reserve);
                    stream->generateConfig()->max_new_tokens = max_new_tokens;
                    if (stop_words) {
                        stream->generateConfig()->stop_words_list = {{2, 3}};
                    }
                    stream->generate_status_->status.store(StreamState::RUNNING);
                    const auto tokens = torch::tensor({{2, 3, 4, 5}}, torch::kInt32);
                    switch (path) {
                        case UpdatePath::Normal:
                            stream->update({tokens, 4});
                            break;
                        case UpdatePath::Speculative: {
                            auto buffer          = std::make_shared<SpeculativeExecutorStreamOutput>();
                            buffer->propose_step = 3;
                            buffer->tokens       = torch::zeros({1, 4}, torch::kInt32);
                            stream->setSPOutputBuffer(buffer);
                            stream->specUpdate(
                                {tokens, 4, torch::tensor({6, 7, 8}, torch::kInt32), torch::Tensor(), torch::Tensor()});
                            break;
                        }
                        case UpdatePath::Pipeline:
                            stream->update({tokens, 4}, false);
                            break;
                    }
                    ASSERT_TRUE(stream->statusInfo().ok()) << stream->statusInfo().ToString();
                    EXPECT_EQ(stream->completeTokenIdsVec(0), (std::vector<int>{1, 1, 1, 1, 1, 1, 2, 3}));
                    EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
                    ASSERT_TRUE(stream->hasOutput());
                    const auto output = stream->nextOutput();
                    ASSERT_TRUE(output.ok());
                    ASSERT_EQ(output.value().generate_outputs.size(), 1u);
                    EXPECT_TRUE(output.value().generate_outputs[0].finished);
                    EXPECT_TRUE(torch::equal(output.value().generate_outputs[0].output_ids,
                                             torch::tensor({{2, 3}}, torch::kInt32)));
                }
            }
        }
    }
}

TEST_F(GenerateStreamTest, lengthCompletionPreservesIgnoreEosAndMinNewTokens) {
    auto builder                                      = GenerateStreamBuilder();
    builder.model_config_.max_seq_len                 = 16;
    builder.model_config_.special_tokens.eos_token_id = 3;
    for (const bool ignore_eos : {false, true}) {
        for (const int min_new_tokens : {0, 5}) {
            SCOPED_TRACE(::testing::Message() << "ignore_eos=" << ignore_eos << ", min_new_tokens=" << min_new_tokens);
            auto stream = builder.createContextStream(std::vector<int>(6, 1));
            stream->setReserveStep(9);
            stream->generateConfig()->max_new_tokens  = 32;
            stream->generateConfig()->min_new_tokens  = min_new_tokens;
            stream->generateConfig()->ignore_eos      = ignore_eos;
            stream->generateConfig()->stop_words_list = {{3}};
            stream->generate_status_->status.store(StreamState::RUNNING);
            stream->update({torch::tensor({{2, 3, 4, 5}}, torch::kInt32), 4}, false);
            ASSERT_TRUE(stream->statusInfo().ok()) << stream->statusInfo().ToString();
            EXPECT_TRUE(stream->hasEvent(StreamEvents::GenerateDone));
            EXPECT_EQ(stream->seqLength(), !ignore_eos && min_new_tokens == 0 ? 8 : 10);
        }
    }
}

TEST_F(GenerateStreamTest, cpuMultiDraftUpdateClearsGpuMirrorAndPreservesAllCandidates) {
    auto stream                = GenerateStreamBuilder().createContextStream({1, 2, 3});
    auto buffer                = std::make_shared<SpeculativeExecutorStreamOutput>();
    buffer->tokens             = torch::zeros({1, 4}, torch::kInt32);
    buffer->propose_tokens_gpu = torch::tensor({9}, torch::kInt32).to(torch::kCUDA);
    stream->setSPOutputBuffer(buffer);
    stream->specUpdate({torch::tensor({{4}}, torch::kInt32),
                        1,
                        torch::tensor({5, 6, 7}, torch::kInt32),
                        torch::Tensor(),
                        torch::Tensor(),
                        torch::Tensor()});
    EXPECT_EQ(stream->getProposeToken(), (std::vector<int>{4, 5, 6, 7}));
    EXPECT_TRUE(torch::equal(buffer->tokens, torch::tensor({{4, 5, 6, 7}}, torch::kInt32)));
    EXPECT_FALSE(buffer->propose_tokens_gpu.defined());
}

// clearMtpAsyncDeviceState rejects stale epochs. A worker that
// captured epoch N must not clear state that step N+1 already published
// under epoch N+1.
TEST_F(GenerateStreamTest, testMtpAsyncDeviceStateStaleEpochReject) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createContextStream({1, 2, 3, 4, 5, 6});

    // Start: epoch counter is 0, state is default-constructed.
    ASSERT_EQ(stream->getMtpAsyncDeviceState().epoch, 0u);
    ASSERT_FALSE(stream->getMtpAsyncDeviceState().accept_len_gpu.defined());

    // Step 1: publish state, capture epoch_1.
    GenerateStream::MtpAsyncDeviceState s1;
    s1.accept_len_gpu      = torch::ones({1}, torch::kInt32);
    const uint64_t epoch_1 = stream->setMtpAsyncDeviceState(std::move(s1));
    ASSERT_EQ(epoch_1, 1u);
    ASSERT_TRUE(stream->getMtpAsyncDeviceState().accept_len_gpu.defined());

    // Step 2: another publish before the worker for epoch_1 ran. Counter
    // bumps; old epoch should now be stale.
    GenerateStream::MtpAsyncDeviceState s2;
    s2.accept_len_gpu      = torch::ones({1}, torch::kInt32) * 2;
    const uint64_t epoch_2 = stream->setMtpAsyncDeviceState(std::move(s2));
    ASSERT_EQ(epoch_2, 2u);
    ASSERT_NE(epoch_1, epoch_2);

    // Stale worker for epoch_1 attempts to clear: must be rejected, state
    // for epoch_2 must remain intact.
    ASSERT_FALSE(stream->clearMtpAsyncDeviceState(epoch_1));
    ASSERT_TRUE(stream->getMtpAsyncDeviceState().accept_len_gpu.defined());
    ASSERT_EQ(stream->getMtpAsyncDeviceState().epoch, epoch_2);

    // Worker for epoch_2 clears successfully.
    ASSERT_TRUE(stream->clearMtpAsyncDeviceState(epoch_2));
    ASSERT_FALSE(stream->getMtpAsyncDeviceState().accept_len_gpu.defined());
    ASSERT_EQ(stream->getMtpAsyncDeviceState().epoch, 0u);

    // Repeated stale clear after the live state is gone is also a no-op
    // (epoch 0 != epoch_2 since state was reset to default).
    ASSERT_FALSE(stream->clearMtpAsyncDeviceState(epoch_2));
}

TEST_F(GenerateStreamTest, testMtpAsyncDeviceStateTracksRealAndUpperBoundSeqLen) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createContextStream({1, 2, 3, 4, 5, 6});

    GenerateStream::MtpAsyncDeviceState state;
    state.previous_seq_len_upper_bound = stream->seqLength();
    state.next_seq_len_upper_bound     = state.previous_seq_len_upper_bound + 2;
    stream->setMtpAsyncDeviceState(std::move(state));

    ASSERT_EQ(stream->getMtpAsyncDeviceState().previous_seq_len_upper_bound, stream->seqLength());
    ASSERT_EQ(stream->getMtpAsyncDeviceState().next_seq_len_upper_bound, stream->seqLength() + 2);
}

TEST_F(GenerateStreamTest, MtpCacheReservationExtendsFullAndPageRRTablesWithoutJoiningWorker) {
    for (const int cp_size : {1, 4}) {
        SCOPED_TRACE(cp_size);
        auto spec                       = test::makeResolvedMhaSpec(DataType::TYPE_FP16, 1, 2, 4);
        spec->kernel_seq_size_per_block = 2;
        auto config                     = test::makeSingleGroupCacheConfig(spec, CacheGroupType::FULL, 1, 32);
        if (cp_size > 1) {
            auto groups                      = config.groups();
            groups.front().policy.cp_mapping = CpBlockMappingMode::BLOCK_ROUND_ROBIN;
            config.setTopology(std::move(groups), config.topology().layers());
            config.local_kv_cache_sharded = true;
        }
        auto       stream            = createMtpCacheStream(config, 5, 2, cp_size);
        auto       pending           = pendingMtpCacheSnapshot(stream, 33);
        const auto original          = stream->getMtpAsyncDeviceState();
        const auto original_physical = original.next_kv_cache_block_id_gpu.cpu();
        const auto original_kernel   = original.next_kv_cache_kernel_block_id_gpu.cpu();

        ASSERT_TRUE(stream->prepareMtpCacheForNextStep());
        EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
        const auto next = stream->getMtpAsyncDeviceState();
        EXPECT_EQ(next.epoch, original.epoch);
        EXPECT_EQ(next.next_seq_len_upper_bound, 33);
        EXPECT_EQ(stream->seqLength(), 5);
        EXPECT_GT(next.next_kv_cache_block_id_gpu.size(2), original_physical.size(2));
        EXPECT_EQ(next.next_kv_cache_kernel_block_id_gpu.size(2), 2 * next.next_kv_cache_block_id_gpu.size(2));
        EXPECT_TRUE(torch::equal(next.next_kv_cache_block_id_gpu.cpu(), cacheTable(stream)));
        EXPECT_TRUE(torch::equal(next.next_kv_cache_kernel_block_id_gpu.cpu(), cacheTable(stream, true)));
        EXPECT_TRUE(torch::equal(original.next_kv_cache_block_id_gpu.cpu(), original_physical));
        EXPECT_TRUE(torch::equal(original.next_kv_cache_kernel_block_id_gpu.cpu(), original_kernel));

        // The same pending round already has capacity; avoid another allocation
        // or snapshot replacement, including when Page-RR has fewer local pages.
        ASSERT_TRUE(stream->prepareMtpCacheForNextStep());
        EXPECT_EQ(stream->getMtpAsyncDeviceState().next_kv_cache_block_id_gpu.data_ptr(),
                  next.next_kv_cache_block_id_gpu.data_ptr());
    }
}

TEST_F(GenerateStreamTest, MtpCacheReservationPreservesLegacyLinearDevicePermutation) {
    for (const bool host_commit_complete : {false, true}) {
        SCOPED_TRACE(host_commit_complete);
        auto       config   = test::makeSimpleLinearCacheConfig(1, 32, 4, DataType::TYPE_BF16, 1, 2);
        auto       stream   = createMtpCacheStream(config, 5, 4);
        auto&      resource = stream->kvCacheMutable();
        const auto tag      = config.groupTags().front();
        ASSERT_GE(resource.blocks(0, tag).size(), 3u);
        ASSERT_GT(resource.blocks(0, tag)[1], 0);
        ASSERT_GT(resource.blocks(0, tag)[2], 0);

        // The device snapshot already represents accepted-slot permutation.
        // Host bookkeeping can be either before or after the equivalent swap
        // while its pending counter is still nonzero.
        resource.swapBlocks(0, tag, 1, 2);
        auto       pending  = pendingMtpCacheSnapshot(stream, 9);
        const auto original = stream->getMtpAsyncDeviceState();
        if (!host_commit_complete) {
            resource.swapBlocks(0, tag, 1, 2);
        }
        ASSERT_TRUE(stream->prepareMtpCacheForNextStep());
        EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
        const auto next = stream->getMtpAsyncDeviceState();
        EXPECT_EQ(next.epoch, original.epoch);
        // Nine tokens at four tokens per block, plus three proposal slots.
        ASSERT_EQ(next.next_kv_cache_block_id_gpu.size(2), 6);
        EXPECT_FALSE(isNullBlockIdx(resource.blocks(0, tag).back()));
        EXPECT_TRUE(
            torch::equal(next.next_kv_cache_block_id_gpu.narrow(2, 0, original.next_kv_cache_block_id_gpu.size(2)),
                         original.next_kv_cache_block_id_gpu));
        EXPECT_TRUE(torch::equal(
            next.next_kv_cache_kernel_block_id_gpu.narrow(2, 0, original.next_kv_cache_kernel_block_id_gpu.size(2)),
            original.next_kv_cache_kernel_block_id_gpu));
        if (!host_commit_complete) {
            resource.swapBlocks(0, tag, 1, 2);
        }
        EXPECT_TRUE(torch::equal(next.next_kv_cache_block_id_gpu.cpu(), cacheTable(stream)));
        EXPECT_TRUE(torch::equal(next.next_kv_cache_kernel_block_id_gpu.cpu(), cacheTable(stream, true)));
    }
}

TEST_F(GenerateStreamTest, MtpCacheReservationExtendsLinearReplayWithoutInvalidatingItsAnchor) {
    auto config          = test::makeSimpleLinearCacheConfig(1, 32, 4, DataType::TYPE_BF16, 1, 2);
    config.linear_replay = LinearReplayPlan::create({0}, 1, 4, {1, 2}, {1, 2}, false, DataType::TYPE_BF16, 1);
    auto stream          = createMtpCacheStream(config, 4, 4);
    ASSERT_TRUE(stream->stream_cache_resource_->prepareLinearReplayResources().ok());
    const auto round = stream->prepareLinearReplayRound();
    ASSERT_TRUE(round.ok());
    ASSERT_NE(round->initial_state_hold, nullptr);
    const auto anchor  = cacheTable(stream);
    // Synchronous admission may already own proposal slots. Cross the actual
    // snapshot extent to exercise an asynchronous extension rather than a hit.
    const int  next_bound = static_cast<int>((anchor.size(2) + 1) * config.seq_size_per_block);
    auto       pending    = pendingMtpCacheSnapshot(stream, next_bound);
    const auto epoch   = stream->getMtpAsyncDeviceState().epoch;

    ASSERT_TRUE(stream->prepareMtpCacheForNextStep());
    EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
    const auto next = stream->getMtpAsyncDeviceState();
    EXPECT_EQ(next.epoch, epoch);
    EXPECT_GT(next.next_kv_cache_block_id_gpu.size(2), anchor.size(2));
    EXPECT_TRUE(torch::equal(next.next_kv_cache_block_id_gpu.cpu(), cacheTable(stream)));
    EXPECT_TRUE(torch::equal(next.next_kv_cache_kernel_block_id_gpu.cpu(), cacheTable(stream, true)));
    EXPECT_EQ(stream->stream_cache_resource_->linearReplayLease(), round->lease);
    EXPECT_EQ(cacheTable(stream)[0][0][0].item<int32_t>(), anchor[0][0][0].item<int32_t>());
}

TEST_F(GenerateStreamTest, ReplayPdTailPreparationMatchesCapacityCheck) {
    constexpr int block_tokens = 64;
    constexpr int host_length  = 180;
    constexpr int next_bound   = 188;  // MTP gamma=3: host + 2 * (gamma + 1), still in the same state page.
    for (const int reserve_step : {0, 4}) {
        SCOPED_TRACE(reserve_step);
        auto config          = test::makeSimpleLinearCacheConfig(1, 32, block_tokens, DataType::TYPE_BF16, 1, 2);
        config.linear_replay = LinearReplayPlan::create({0}, 1, 4, {1, 2}, {1, 2}, false, DataType::TYPE_BF16, 1);
        auto       stream    = createMtpCacheStream(config, host_length, reserve_step, 1, /*prepare_decode=*/false);
        auto&      resource  = stream->streamCacheResource();
        auto&      blocks    = stream->kvCacheMutable();
        const auto tag       = config.groupTags().front();
        const auto manager   = resource.resourceContext().cache_manager;
        const auto pool      = manager->coordinator_manager_->groupBlockPools().front();
        ASSERT_TRUE(stream->isContextStream());
        ASSERT_EQ(blocks.blocks(0, tag).size(), 3u);
        // PD transfers only the LINEAR group's last state page. Preserve that
        // canonical state and remove the earlier request refs as the handoff does.
        const auto anchor = blocks.blocks(0, tag)[2];
        for (size_t position = 0; position < 2; ++position) {
            const auto block = blocks.blocks(0, tag)[position];
            if (!isNullBlockIdx(block)) {
                pool->decRef(block);
                blocks.mutableBlockIds(0, tag).remove({position});
            }
        }
        ASSERT_TRUE(isNullBlockIdx(blocks.blocks(0, tag)[1]));
        ASSERT_TRUE(resource.prepareLinearReplayResources().ok());
        ASSERT_EQ(resource.linearReplayLease(), nullptr) << "context preparation must still take its early return";
        stream->setIsContextStream(false);
        ASSERT_TRUE(resource.incrKVBlock().ok());
        const size_t expected_slots = 3 + (reserve_step == 0 ? 0 : reserve_step - 1);
        EXPECT_EQ(blocks.blocks(0, tag).size(), expected_slots) << "ordinary proposal capacity must be retained";
        EXPECT_EQ(blocks.blocks(0, tag)[2], anchor);
        EXPECT_EQ(resource.singleBatchNeedBlocks(next_bound, reserve_step), 0);

        auto pending = pendingMtpCacheSnapshot(stream, next_bound);
        for (int iteration = 0; iteration < 3; ++iteration) {
            SCOPED_TRACE(iteration);
            const auto before = stream->getMtpAsyncDeviceState();
            ASSERT_TRUE(stream->prepareMtpCacheForNextStep());
            EXPECT_EQ(resource.singleBatchNeedBlocks(next_bound, reserve_step), 0)
                << "a successful reserve must satisfy the following capacity check";
            stream->generate_status_->handleRunning();
            const auto after = stream->getMtpAsyncDeviceState();
            EXPECT_TRUE(GenerateStream::hasMtpCacheSnapshot(after));
            if (!GenerateStream::hasMtpCacheSnapshot(after)) {
                break;
            }
            EXPECT_EQ(after.epoch, before.epoch);
            EXPECT_EQ(after.next_kv_cache_block_id_gpu.data_ptr(), before.next_kv_cache_block_id_gpu.data_ptr());
            EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
        }
    }
}

TEST_F(GenerateStreamTest, MtpCacheReservationJoinsBeforePublishingBackfilledLegacySlots) {
    auto       config   = test::makeSimpleLinearCacheConfig(1, 32, 4, DataType::TYPE_BF16, 1, 2);
    auto       stream   = createMtpCacheStream(config, 5, 4);
    auto&      resource = stream->kvCacheMutable();
    const auto tag      = config.groupTags().front();
    const auto pool     = stream->stream_cache_resource_->resourceContext()
                          .cache_manager->coordinator_manager_->groupBlockPools()
                          .front();
    // Make an old sparse slot that the larger accepted-length bound requires.
    // Its device location differs because an accepted-slot swap is pending.
    pool->decRef(resource.blocks(0, tag)[2]);
    resource.mutableBlockIds(0, tag).remove({2});
    resource.swapBlocks(0, tag, 1, 2);
    auto pending = pendingMtpCacheSnapshot(stream, 9);
    resource.swapBlocks(0, tag, 1, 2);
    const auto original = stream->getMtpAsyncDeviceState();

    EXPECT_FALSE(stream->prepareMtpCacheForNextStep());
    EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
    EXPECT_GT(resource.blocks(0, tag)[2], 0);
    const auto unchanged = stream->getMtpAsyncDeviceState();
    EXPECT_EQ(unchanged.epoch, original.epoch);
    EXPECT_EQ(unchanged.next_kv_cache_block_id_gpu.data_ptr(), original.next_kv_cache_block_id_gpu.data_ptr());
    EXPECT_EQ(unchanged.next_kv_cache_kernel_block_id_gpu.data_ptr(),
              original.next_kv_cache_kernel_block_id_gpu.data_ptr());

    // The existing joined path invalidates both snapshots and regathers the
    // authoritative host table, rather than applying a second GPU permutation.
    resource.swapBlocks(0, tag, 1, 2);
    pending.reset();
    EXPECT_EQ(stream->moveToNext(), StreamState::RUNNING);
    EXPECT_FALSE(stream->hasMtpCacheSnapshot());
}

TEST_F(GenerateStreamTest, MtpCacheReservationDoesNotJoinNormalDecodeButRequiresCompleteMtpSnapshot) {
    GenerateStreamBuilder builder;
    auto                  stream = builder.createDecoderStream({1, 2, 3}, {4});
    markRunning(stream);
    stream->incPendingAsyncBookkeeping();
    auto pending =
        std::shared_ptr<void>(nullptr, [stream](void*) { stream->decPendingAsyncBookkeepingAndMaybeRelease(); });
    GenerateStream::NormalAsyncDeviceState normal;
    normal.next_real_seq_len = stream->seqLength() + 1;
    stream->setNormalAsyncDeviceState(std::move(normal));
    EXPECT_TRUE(stream->prepareMtpCacheForNextStep());
    stream->setMtpAsyncDeviceState({});
    EXPECT_FALSE(stream->prepareMtpCacheForNextStep());
    EXPECT_TRUE(stream->hasPendingAsyncBookkeeping());
    pending.reset();
    EXPECT_TRUE(stream->prepareMtpCacheForNextStep());
}

TEST_F(GenerateStreamTest, testMtpAsyncDeviceStatePublishesCoherentConcurrentSnapshots) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createContextStream({1, 2, 3, 4, 5, 6});

    constexpr int            publishes_per_writer = 1000;
    std::atomic<bool>        start{false};
    std::atomic<bool>        writers_done{false};
    std::atomic<bool>        incoherent_snapshot{false};
    std::vector<std::thread> writers;
    for (int writer_id = 0; writer_id < 2; ++writer_id) {
        writers.emplace_back([&, writer_id] {
            while (!start.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 1; i <= publishes_per_writer; ++i) {
                const int                           marker = writer_id * publishes_per_writer + i;
                GenerateStream::MtpAsyncDeviceState state;
                state.previous_seq_len_upper_bound = marker;
                state.next_seq_len_upper_bound     = marker;
                stream->setMtpAsyncDeviceState(std::move(state));
            }
        });
    }
    std::thread reader([&] {
        while (!start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        while (!writers_done.load(std::memory_order_acquire)) {
            const auto state = stream->getMtpAsyncDeviceState();
            if (state.epoch != 0 && state.previous_seq_len_upper_bound != state.next_seq_len_upper_bound) {
                incoherent_snapshot.store(true, std::memory_order_release);
            }
        }
    });

    start.store(true, std::memory_order_release);
    for (auto& writer : writers) {
        writer.join();
    }
    writers_done.store(true, std::memory_order_release);
    reader.join();

    EXPECT_FALSE(incoherent_snapshot.load(std::memory_order_acquire));
    EXPECT_EQ(stream->getMtpAsyncDeviceState().epoch, 2u * publishes_per_writer);
}

// setSpecDecodeDeviceState / clearSpecDecodeDeviceState
// continue to work as wrappers around the new struct API.
TEST_F(GenerateStreamTest, testMtpAsyncDeviceStateBackCompatWrappers) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createContextStream({1, 2, 3, 4, 5, 6});

    auto accept_len     = torch::ones({1}, torch::kInt32);
    auto accept_tokens  = torch::ones({1, 2}, torch::kInt32);
    auto next_seq_len   = torch::ones({1}, torch::kInt32) * 7;
    auto propose_tokens = torch::ones({1, 4}, torch::kInt32);

    stream->setSpecDecodeDeviceState(accept_len, accept_tokens, next_seq_len, propose_tokens);
    ASSERT_TRUE(stream->getAcceptLenGpu().defined());
    ASSERT_TRUE(stream->getAcceptTokensGpu().defined());
    ASSERT_TRUE(stream->getNextSeqLenGpu().defined());
    ASSERT_TRUE(stream->getProposeTokensGpu().defined());

    stream->clearSpecDecodeDeviceState();
    ASSERT_FALSE(stream->getAcceptLenGpu().defined());
    ASSERT_FALSE(stream->getAcceptTokensGpu().defined());
    ASSERT_FALSE(stream->getNextSeqLenGpu().defined());
    ASSERT_FALSE(stream->getProposeTokensGpu().defined());
}
TEST_F(GenerateStreamTest, testDynamicBeamLayoutDependsOnCurrentTransition) {
    ModelConfig model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 10;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;

    auto input                                 = std::make_shared<GenerateInput>();
    input->input_ids                           = torch::tensor({2}, torch::kInt32);
    input->generate_config                     = std::make_shared<GenerateConfig>();
    input->generate_config->variable_num_beams = {1, 2, 1};
    auto stream =
        std::make_shared<NormalGenerateStream>(input, model_config, runtime_config, resource_context, nullptr);

    EXPECT_FALSE(stream->usesBeamSearchTokenLayoutForCurrentStep());
    stream->setSeqLength(2);
    EXPECT_TRUE(stream->usesBeamSearchTokenLayoutForCurrentStep());
    stream->setSeqLength(3);
    EXPECT_TRUE(stream->usesBeamSearchTokenLayoutForCurrentStep());
    stream->setSeqLength(4);
    EXPECT_FALSE(stream->usesBeamSearchTokenLayoutForCurrentStep());
}

TEST_F(GenerateStreamTest, testDynamicBeamOutputUsesUpdatedCurrentBatchSize) {
    ModelConfig model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 10;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;

    auto input                                 = std::make_shared<GenerateInput>();
    input->input_ids                           = torch::tensor({2}, torch::kInt32);
    input->generate_config                     = std::make_shared<GenerateConfig>();
    input->generate_config->variable_num_beams = {2, 3};
    auto stream =
        std::make_shared<NormalGenerateStream>(input, model_config, runtime_config, resource_context, nullptr);

    auto beam_tokens    = torch::tensor({2, 4, 2, 7}, torch::kInt32).reshape({2, 2});
    int  error_token_id = 0;
    ASSERT_TRUE(
        stream->complete_token_ids_->update(beam_tokens, 0, 1, 1, 8, 10, true, stream->streamId(), error_token_id));
    stream->resizeSubGenerateStatus(2);
    ASSERT_EQ(stream->currentBatchSize(), 2);
    ASSERT_EQ(stream->nextBatchSize(), 3);

    auto outputs = stream->prepareGenerateOutput({beam_tokens,
                                                  1,
                                                  torch::Tensor(),
                                                  torch::Tensor(),
                                                  torch::Tensor(),
                                                  torch::Tensor(),
                                                  torch::Tensor(),
                                                  torch::Tensor(),
                                                  torch::Tensor(),
                                                  torch::Tensor()},
                                                 stream->seqLength());
    ASSERT_EQ(outputs.generate_outputs.size(), 2);
    EXPECT_EQ(outputs.generate_outputs[0].output_ids[0][0].item<int32_t>(), 4);
    EXPECT_EQ(outputs.generate_outputs[1].output_ids[0][0].item<int32_t>(), 7);
}

TEST_F(GenerateStreamTest, testDynamicBeamSoftmaxHistoryFollowsParentRows) {
    ModelConfig model_config;
    model_config.max_seq_len = 8;
    model_config.vocab_size  = 10;
    RuntimeConfig   runtime_config;
    ResourceContext resource_context;

    auto input                                   = std::make_shared<GenerateInput>();
    input->input_ids                             = torch::tensor({2}, torch::kInt32);
    input->generate_config                       = std::make_shared<GenerateConfig>();
    input->generate_config->variable_num_beams   = {2, 3};
    input->generate_config->max_new_tokens       = 3;
    input->generate_config->return_softmax_probs = true;
    auto stream =
        std::make_shared<NormalGenerateStream>(input, model_config, runtime_config, resource_context, nullptr);

    int  error_token_id = 0;
    auto first_tokens   = torch::tensor({2, 4, 2, 7}, torch::kInt32).reshape({2, 2});
    ASSERT_TRUE(
        stream->complete_token_ids_->update(first_tokens, 0, 1, 1, 8, 10, true, stream->streamId(), error_token_id));
    stream->setSoftmaxProbs(torch::tensor({0.1f, 0.2f}).reshape({2, 1}), 1, torch::tensor({0, 0}, torch::kInt32));

    auto second_tokens = torch::tensor({2, 7, 1, 2, 7, 3, 2, 4, 5}, torch::kInt32).reshape({3, 3});
    ASSERT_TRUE(
        stream->complete_token_ids_->update(second_tokens, 0, 1, 1, 8, 10, true, stream->streamId(), error_token_id));
    stream->setSoftmaxProbs(
        torch::tensor({0.3f, 0.4f, 0.5f}).reshape({3, 1}), 2, torch::tensor({1, 1, 0}, torch::kInt32));

    auto probabilities = stream->getSoftmaxProbs();
    EXPECT_FLOAT_EQ(probabilities[0][1].item<float>(), 0.2f);
    EXPECT_FLOAT_EQ(probabilities[1][1].item<float>(), 0.2f);
    EXPECT_FLOAT_EQ(probabilities[2][1].item<float>(), 0.1f);
    EXPECT_FLOAT_EQ(probabilities[0][2].item<float>(), 0.3f);
    EXPECT_FLOAT_EQ(probabilities[1][2].item<float>(), 0.4f);
    EXPECT_FLOAT_EQ(probabilities[2][2].item<float>(), 0.5f);

    stream->setSoftmaxProbs(torch::tensor({0.6f, 0.7f, 0.8f}).reshape({3, 1}), 3, torch::Tensor());
    EXPECT_EQ(probabilities.size(0), 3);
    EXPECT_EQ(probabilities.size(1), 4);
    EXPECT_FLOAT_EQ(probabilities[0][3].item<float>(), 0.6f);
    EXPECT_FLOAT_EQ(probabilities[1][3].item<float>(), 0.7f);
    EXPECT_FLOAT_EQ(probabilities[2][3].item<float>(), 0.8f);
}

TEST_F(GenerateStreamTest, timeInfoSeparatesLegacyWaitFromRunningMilestone) {
    auto builder = GenerateStreamBuilder();

    auto waiting_error = builder.createComplexContextStream({1, 2, 3});
    waiting_error->resetBeginTime(autil::TimeUtility::currentTimeInMicroSeconds() - 2000);
    waiting_error->reportError(ErrorCode::CANCELLED, "cancelled while waiting");
    EXPECT_EQ(waiting_error->moveToNext(), StreamState::FINISHED);
    auto waiting_info = waiting_error->getTimeInfo();
    EXPECT_GT(waiting_info.wait_time_us, 0);
    EXPECT_FALSE(waiting_info.running_started);
    EXPECT_EQ(waiting_info.running_started_time_us, 0);

    auto loading_error = builder.createComplexContextStream({1, 2, 3});
    {
        std::lock_guard<std::mutex> lock(*loading_error->mutex_);
        loading_error->generate_status_->status.store(StreamState::LOADING_CACHE);
        loading_error->wait_time_us_ = 1234;
    }
    loading_error->reportError(ErrorCode::CANCELLED, "cancelled while loading");
    EXPECT_EQ(loading_error->moveToNext(), StreamState::FINISHED);
    auto loading_info = loading_error->getTimeInfo();
    EXPECT_EQ(loading_info.wait_time_us, 1234);
    EXPECT_FALSE(loading_info.running_started);

    auto running = builder.createComplexContextStream({1, 2, 3});
    running->reportEvent(StreamEvents::CanRun);
    EXPECT_EQ(running->moveToNext(), StreamState::RUNNING);
    auto running_info = running->getTimeInfo();
    EXPECT_TRUE(running_info.running_started);
    EXPECT_GE(running_info.running_started_time_us, running_info.begin_time_us);
    const auto reset_begin_time_us = autil::TimeUtility::currentTimeInMicroSeconds();
    running->resetBeginTime(reset_begin_time_us);
    auto reset_info = running->getTimeInfo();
    EXPECT_EQ(reset_info.begin_time_us, reset_begin_time_us);
    EXPECT_EQ(reset_info.running_started_time_us, reset_begin_time_us);
    EXPECT_EQ(reset_info.wait_time_us, 0);
}

TEST_F(GenerateStreamTest, timeInfoPublishesFirstTokenAndGenerateDoneOnlyAfterCommit) {
    auto builder = GenerateStreamBuilder();

    auto       invalid            = builder.createComplexContextStream({1, 2, 3});
    const auto invalid_seq_length = invalid->seqLength();
    updateOneToken(invalid, 1024);
    auto invalid_info = invalid->getTimeInfo();
    EXPECT_EQ(invalid->seqLength(), invalid_seq_length);
    EXPECT_FALSE(invalid_info.first_token_committed);
    EXPECT_EQ(invalid_info.first_token_time_us, 0);
    EXPECT_FALSE(invalid_info.generation_done);

    auto valid                             = builder.createComplexContextStream({1, 2, 3}, RoleType::PREFILL);
    valid->generateConfig()->pd_separation = true;
    valid->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(valid->moveToNext(), StreamState::RUNNING);
    updateOneToken(valid, 42);

    auto info = valid->getTimeInfo();
    EXPECT_TRUE(info.running_started);
    EXPECT_TRUE(info.first_token_committed);
    EXPECT_TRUE(info.generation_done);
    EXPECT_EQ(info.first_token_rt_us, info.first_token_time_us - info.begin_time_us);
    EXPECT_GE(info.first_token_time_us, info.running_started_time_us);
    EXPECT_GE(info.generation_done_time_us, info.first_token_time_us);
    EXPECT_EQ(valid->getStatus(), StreamState::RUNNING);
}

TEST_F(GenerateStreamTest, timeInfoFirstTokenRtStaysFrozenAcrossBeginReset) {
    auto builder                            = GenerateStreamBuilder();
    auto stream                             = builder.createComplexContextStream({1, 2, 3});
    stream->generateConfig()->pd_separation = true;
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);

    // Pin begin 100ms in the past BEFORE the first token commits so the frozen
    // latency is deterministically large. firstTokenLatencyUs() only guarantees
    // non-negative, so a same-microsecond commit could otherwise freeze a legal
    // 0 and make the > 0 vs clamp distinction flaky.
    const auto pinned_begin_us = autil::TimeUtility::currentTimeInMicroSeconds() - 100000;
    stream->resetBeginTime(pinned_begin_us);
    updateOneToken(stream, 42);

    const auto committed = stream->getTimeInfo();
    ASSERT_TRUE(committed.first_token_committed);
    ASSERT_GT(committed.first_token_rt_us, 0);
    // Before the later reset, the frozen latency equals the naive subtraction.
    EXPECT_EQ(committed.first_token_rt_us, committed.first_token_time_us - committed.begin_time_us);

    // A scheduler can reset the begin time after the first token commits.
    // The reported latency must retain the value captured at commit.
    const auto later_begin_us = committed.first_token_time_us + 100000;
    stream->resetBeginTime(later_begin_us);

    const auto after_reset = stream->getTimeInfo();
    EXPECT_EQ(after_reset.begin_time_us, later_begin_us);
    ASSERT_LT(after_reset.first_token_time_us, after_reset.begin_time_us);  // recompute would be < 0
    EXPECT_GT(after_reset.first_token_rt_us, 0);                            // not clamped to 0
    EXPECT_EQ(after_reset.first_token_rt_us, committed.first_token_rt_us);  // frozen across reset
}

TEST_F(GenerateStreamTest, firstTokenNotCommittedWhenMaxTokenTruncatesNewTokensToZero) {
    auto       builder        = GenerateStreamBuilder();
    auto       stream         = builder.createComplexContextStream({1, 2, 3});
    const auto seq_length     = stream->seqLength();
    int        error_token_id = -1;

    // max_token_num == input_length == seq_length forces num_new_tokens to be
    // truncated to 0. The commit predicate must reject this via the
    // num_new_tokens > 0 half; the legacy seq_length_==input_length-only
    // predicate would have wrongly stamped a first token here.
    const auto new_tokens = torch::full({1, 1}, 42, torch::TensorOptions().dtype(torch::kInt32));
    ASSERT_TRUE(stream->complete_token_ids_->update(new_tokens,
                                                    /*begin_time_us=*/1,
                                                    /*num_new_tokens=*/1,
                                                    /*input_length=*/seq_length,
                                                    /*max_token_num=*/seq_length,
                                                    /*vocab_size=*/1024,
                                                    /*is_beam_search=*/false,
                                                    stream->streamId(),
                                                    error_token_id));

    const auto info = stream->getTimeInfo();
    EXPECT_EQ(stream->seqLength(), seq_length);
    EXPECT_FALSE(info.first_token_committed);
    EXPECT_EQ(info.first_token_time_us, 0);
    EXPECT_EQ(info.first_token_rt_us, 0);
}

TEST_F(GenerateStreamTest, timeInfoSnapshotIsCoherentDuringLifecyclePublication) {
    auto builder                            = GenerateStreamBuilder();
    auto stream                             = builder.createComplexContextStream({1, 2, 3}, RoleType::PREFILL);
    stream->generateConfig()->pd_separation = true;

    std::atomic<bool>  start{false};
    std::atomic<bool>  done{false};
    std::atomic<bool>  inconsistent{false};
    std::atomic<bool>  observed_committed{false};
    std::promise<void> first_snapshot;
    auto               first_snapshot_signal = first_snapshot.get_future();

    auto reader = std::async(std::launch::async, [&] {
        // Wall-clock bounded spins so a failed producer can never wedge this
        // task (and thus the whole target) forever.
        const auto spin_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!start.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() > spin_deadline) {
                return;
            }
            std::this_thread::yield();
        }
        bool first_snapshot_published = false;
        while (!done.load(std::memory_order_acquire)) {
            if (std::chrono::steady_clock::now() > spin_deadline) {
                if (!first_snapshot_published) {
                    first_snapshot.set_value();  // never leave the producer blocked on wait_for
                }
                return;
            }
            const auto info = stream->getTimeInfo();
            if (!first_snapshot_published) {
                first_snapshot.set_value();
                first_snapshot_published = true;
            }
            if (info.running_started != (info.running_started_time_us > 0)
                || info.first_token_committed != (info.first_token_time_us > 0)
                || info.generation_done != (info.generation_done_time_us > 0)
                || (info.first_token_committed && info.first_token_rt_us < 0)
                || (info.running_started && info.first_token_committed
                    && info.first_token_time_us < info.running_started_time_us)
                || (info.first_token_committed && info.generation_done
                    && info.generation_done_time_us < info.first_token_time_us)) {
                inconsistent.store(true, std::memory_order_release);
                return;
            }
            if (info.first_token_committed) {
                observed_committed.store(true, std::memory_order_release);
            }
            std::this_thread::yield();
        }
    });

    // Declared after `reader` so it is destroyed FIRST: sets `done` on every
    // exit path (including ASSERT early-return and exceptions) before the future
    // is waited on, so reader.get()/~future can never block on a spinning task.
    struct DoneGuard {
        std::atomic<bool>& flag;
        ~DoneGuard() {
            flag.store(true, std::memory_order_release);
        }
    } done_guard{done};

    start.store(true, std::memory_order_release);
    ASSERT_EQ(first_snapshot_signal.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    stream->reportEvent(StreamEvents::CanRun);
    ASSERT_EQ(stream->moveToNext(), StreamState::RUNNING);
    updateOneToken(stream, 42);

    // Hand-shake: keep the stream published until the reader has actually
    // observed the post-commit snapshot (or flagged an inconsistency), so the
    // coherence check covers the published state instead of passing vacuously.
    const auto observe_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!observed_committed.load(std::memory_order_acquire) && !inconsistent.load(std::memory_order_acquire)
           && std::chrono::steady_clock::now() < observe_deadline) {
        std::this_thread::yield();
    }
    done.store(true, std::memory_order_release);
    reader.get();

    EXPECT_FALSE(inconsistent.load(std::memory_order_acquire));
    EXPECT_TRUE(observed_committed.load(std::memory_order_acquire));
    const auto final_info = stream->getTimeInfo();
    EXPECT_TRUE(final_info.running_started);
    EXPECT_TRUE(final_info.first_token_committed);
    EXPECT_TRUE(final_info.generation_done);
}

TEST_F(GenerateStreamTest, testChunkedPrefillWindowAndUpdate) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createChunkedContextStream(makeInputIds(10));

    ASSERT_FALSE(stream->useChunkWindow());
    ASSERT_EQ(stream->contextLength(), 10);

    markRunning(stream);
    expectChunkWindow(stream, /*prefix=*/0, /*length=*/8, /*is_last=*/false);

    const int original_seq_len = stream->seqLength();
    updateOneToken(stream, 101);
    ASSERT_TRUE(stream->isContextStream());
    ASSERT_EQ(stream->seqLength(), original_seq_len);
    expectChunkWindow(stream, /*prefix=*/8, /*length=*/2, /*is_last=*/true);

    updateOneToken(stream, 101);
    ASSERT_FALSE(stream->isContextStream());
    ASSERT_EQ(stream->seqLength(), original_seq_len + 1);
}

TEST_F(GenerateStreamTest, testChunkedPrefillTokenCountsIncludeCacheOnce) {
    struct TestCase {
        int              reuse_length;
        int              initial_reuse_length;
        std::vector<int> compute_tokens;
        std::vector<int> tokens_with_cache;
    };
    const std::vector<TestCase> cases{{0, 0, {8, 8, 4}, {8, 8, 4}},
                                      {4, 4, {8, 8}, {12, 8}},
                                      {4, 8, {8, 8}, {12, 8}},
                                      {19, 19, {1}, {20}},
                                      {20, 20, {0}, {20}}};
    for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
        for (const auto& test_case : cases) {
            SCOPED_TRACE(testing::Message()
                         << "role=" << static_cast<int>(role) << ", reuse=" << test_case.reuse_length);
            GenerateStreamBuilder builder;
            auto                  stream = builder.createChunkedContextStream(
                makeInputIds(20), role, 8, [](GenerateInput& input, GenerateConfig&) { input.priority = 7; });
            ASSERT_FALSE(stream->hasError());
            stream->setReuseLength(test_case.reuse_length);
            // Initial cache-hit metrics may use canonical CP tokens while reuseLength is rank-local.
            stream->setInitialReuseLength(test_case.initial_reuse_length);
            markRunning(stream);

            size_t total_tokens_with_cache = 0;
            size_t total_compute_tokens    = 0;
            for (size_t chunk = 0; chunk < test_case.compute_tokens.size(); ++chunk) {
                SCOPED_TRACE(chunk);
                StreamGroups groups({stream});
                const auto   counts = groups.tokenCountsByPriority().at(7);
                EXPECT_EQ(groups.contextExecuteTokenSize(), test_case.compute_tokens[chunk]);
                EXPECT_EQ(groups.contextExecuteTokenSizeWithCache(), test_case.tokens_with_cache[chunk]);
                EXPECT_EQ(counts.context, test_case.compute_tokens[chunk]);
                EXPECT_EQ(counts.context_with_cache, test_case.tokens_with_cache[chunk]);
                EXPECT_EQ(counts.total, test_case.compute_tokens[chunk]);
                EXPECT_EQ(groups.tokenCountsByPriority().at(7).context_with_cache, counts.context_with_cache);
                total_compute_tokens += groups.contextExecuteTokenSize();
                total_tokens_with_cache += groups.contextExecuteTokenSizeWithCache();
                if (chunk + 1 < test_case.compute_tokens.size()) {
                    ASSERT_TRUE(stream->isMiddleChunk());
                    stream->advanceChunk();
                }
            }
            EXPECT_TRUE(stream->isLastChunk());
            EXPECT_EQ(total_compute_tokens, 20 - test_case.reuse_length);
            EXPECT_EQ(total_tokens_with_cache, 20);
        }
    }
}

TEST_F(GenerateStreamTest, testUnchunkedPrefillTokenCountsIncludeCache) {
    for (const int reuse_length : {0, 4, 19, 20}) {
        SCOPED_TRACE(reuse_length);
        GenerateStreamBuilder builder;
        auto                  stream = builder.createChunkedContextStream(makeInputIds(20), RoleType::PREFILL, 0);
        stream->setReuseLength(reuse_length);
        stream->setInitialReuseLength(reuse_length);
        markRunning(stream);
        ASSERT_FALSE(stream->chunkedPrefillEnabled());
        StreamGroups groups({stream});
        const auto   counts = groups.tokenCountsByPriority().at(stream->priority());
        EXPECT_EQ(groups.contextExecuteTokenSize(), 20 - reuse_length);
        EXPECT_EQ(groups.contextExecuteTokenSizeWithCache(), 20);
        EXPECT_EQ(counts.context, 20 - reuse_length);
        EXPECT_EQ(counts.context_with_cache, 20);
    }
}

TEST_F(GenerateStreamTest, frontendMetricsAccumulateAcrossChunkedPrefillWithoutPublishingTokens) {
    auto stream = GenerateStreamBuilder().createChunkedContextStream(
        makeInputIds(10), RoleType::PREFILL, 8, [](GenerateInput&, GenerateConfig& config) {
            config.frontend_metric_streaming = true;
            config.ignore_eos                = true;
            config.max_new_tokens            = 1;
        });
    markRunning(stream);
    const std::vector<GenerateStreamPtr> streams{stream};
    {
        FrontendMetricsStep<GenerateStreamPtr> step(streams);
        updateOneToken(stream, 101);
        EXPECT_TRUE(stream->isContextStream());
        EXPECT_TRUE(step.publish({8, 8, 0, 100, std::nullopt}));
    }
    auto middle = stream->nextOutput(1);
    ASSERT_TRUE(middle.ok());
    EXPECT_TRUE(middle.value().frontend_metric_only);
    EXPECT_EQ(middle.value().frontend_input_len, 10);
    EXPECT_EQ(middle.value().frontend_output_len, 0);
    EXPECT_EQ(middle.value().frontend_context_token_num, 8);
    {
        FrontendMetricsStep<GenerateStreamPtr> step(streams);
        updateOneToken(stream, 101);
        EXPECT_TRUE(step.publish({2, 2, 0, 50, std::nullopt}));
        EXPECT_FALSE(stream->hasOutput());
    }
    auto final = stream->nextOutput(1);
    ASSERT_TRUE(final.ok());
    EXPECT_FALSE(final.value().frontend_metric_only);
    EXPECT_EQ(final.value().frontend_context_token_num, 10);
    EXPECT_EQ(final.value().frontend_context_execute_time_us, 150);
    EXPECT_EQ(final.value().frontend_output_len, 1);
    EXPECT_TRUE(final.value().generate_outputs[0].finished);
}

TEST_F(GenerateStreamTest, testChunkedPrefillMiddleChunkPropagatesWorkerError) {
    auto             stream                = createRunningMiddleChunk();
    const int        original_reuse_length = stream->reuseLength();
    const int        original_seq_length   = stream->seqLength();
    StreamUpdateInfo update_info{};
    update_info.error_info = ErrorInfo(ErrorCode::EXECUTION_EXCEPTION, "middle chunk worker failed");

    stream->update(update_info);

    expectMiddleChunkWorkerError(stream, original_reuse_length, original_seq_length);
}

TEST_F(GenerateStreamTest, testChunkedPrefillReuseStartAndInitialReuseFrozen) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createChunkedContextStream(makeInputIds(18));
    stream->setReuseLength(8);
    stream->setInitialReuseLength(8);
    markRunning(stream);

    expectChunkWindow(stream, /*prefix=*/8, /*length=*/8, /*is_last=*/false);
    EXPECT_EQ(stream->cacheStorePublishStartToken(), 0);
    stream->advanceChunk();
    expectChunkWindow(stream, /*prefix=*/16, /*length=*/2, /*is_last=*/true);
    EXPECT_EQ(stream->cacheStorePublishStartToken(), 16);
    ASSERT_EQ(stream->initialReuseLength(), 8);
}

TEST_F(GenerateStreamTest, testChunkedPrefillSpecUpdateMiddleChunkDiscards) {
    auto      stream           = createRunningMiddleChunk();
    const int original_seq_len = stream->seqLength();

    auto new_tokens = torch::tensor(std::vector<int32_t>{101}, torch::kInt32).reshape({1, 1});
    stream->specUpdate({new_tokens, 1, torch::tensor({42}, torch::kInt32), torch::Tensor(), torch::Tensor()});
    ASSERT_TRUE(stream->isContextStream());
    ASSERT_EQ(stream->seqLength(), original_seq_len);
    expectChunkWindow(stream, /*prefix=*/8, /*length=*/2, /*is_last=*/true);
}

TEST_F(GenerateStreamTest, testHiddenStateCaptureRequiresFullPromptWithoutCacheReuse) {
    GenerateStreamBuilder builder;
    builder.enableHiddenStateCapture();
    struct TestCase {
        const char* name;
        RoleType    role;
        int         max_new_tokens;
        bool        capture_hidden_states;
        bool        reuse_cache;
        bool        expected_full_context;
        bool        expected_candidate;
    };
    const TestCase cases[] = {
        {"generation-default", RoleType::PDFUSION, 1, false, true, false, false},
        {"generation-no-reuse-without-capture", RoleType::PREFILL, 1, false, false, false, false},
        {"generation-opt-in", RoleType::PDFUSION, 1, true, false, true, true},
        {"prefill-generation-opt-in", RoleType::PREFILL, 1, true, false, true, true},
        {"generation-reuse-conflict", RoleType::PREFILL, 1, true, true, false, false},
        {"zero-token-legacy", RoleType::PREFILL, 0, false, true, true, true},
        {"pdfusion-zero-token-legacy", RoleType::PDFUSION, 0, false, true, true, true},
        {"zero-token-explicit-capture", RoleType::PREFILL, 0, true, false, true, true},
        {"zero-token-explicit-reuse-conflict", RoleType::PREFILL, 0, true, true, true, false},
        {"decode-opt-in", RoleType::DECODE, 1, true, false, false, false},
        {"vit-opt-in", RoleType::VIT, 1, true, false, false, false},
        {"frontend-opt-in", RoleType::FRONTEND, 1, true, false, false, false},
    };
    for (const auto& test_case : cases) {
        SCOPED_TRACE(test_case.name);
        auto stream = builder.createChunkedContextStream({1, 2}, test_case.role, /*chunk_size=*/0);
        ASSERT_FALSE(stream->generateConfig()->capture_hidden_states);
        stream->generateConfig()->max_new_tokens        = test_case.max_new_tokens;
        stream->generateConfig()->capture_hidden_states = test_case.capture_hidden_states;
        stream->generateConfig()->reuse_cache           = test_case.reuse_cache;
        ASSERT_FALSE(stream->hasError());
        EXPECT_EQ(stream->requiresFullContextForHiddenStateCapture(), test_case.expected_full_context);
        EXPECT_EQ(stream->isHiddenStateCaptureCandidate(), test_case.expected_candidate);
        ASSERT_FALSE(stream->hasHiddenStateCaptureReservation());
        auto& resource                 = stream->streamCacheResource();
        auto& deployment               = resource.resource_context_;
        deployment.reuse_cache         = true;
        deployment.enable_device_cache = true;
        deployment.enable_memory_cache = true;
        deployment.enable_disk_cache   = true;
        deployment.enable_remote_cache = true;
        for (const bool ignore_request_switches : {false, true}) {
            SCOPED_TRACE(ignore_request_switches);
            deployment.ignore_request_cache_switches = ignore_request_switches;
            const bool expected_reuse                = test_case.max_new_tokens != 0
                                                       && (ignore_request_switches || test_case.reuse_cache);
            EXPECT_EQ(resource.reuseCache(), expected_reuse);
            EXPECT_EQ(resource.enableCacheLookup(), expected_reuse);
            EXPECT_EQ(resource.insertTarget(), expected_reuse ? Tier::DEVICE : Tier::NONE);
        }
        EXPECT_EQ(stream->generateConfig()->isPrefillOnly(), test_case.max_new_tokens == 0);
        if (test_case.expected_candidate) {
            stream->setHiddenStateCaptureReservation(std::make_shared<HiddenStateCaptureReservation>([]() noexcept {}));
            EXPECT_FALSE(resource.reuseCache());
            EXPECT_FALSE(resource.enableCacheLookup());
            EXPECT_EQ(resource.insertTarget(), Tier::NONE);
            stream->setReuseLength(1);
            EXPECT_FALSE(stream->isHiddenStateCaptureCandidate());
            stream->setReuseLength(0);
            EXPECT_TRUE(stream->isHiddenStateCaptureCandidate());
            stream->setIsContextStream(false);
            EXPECT_FALSE(stream->isHiddenStateCaptureCandidate());
            stream->setIsContextStream(true);
            EXPECT_TRUE(stream->isHiddenStateCaptureCandidate());
            stream->step();
            EXPECT_FALSE(stream->isHiddenStateCaptureCandidate());
        }
    }
}

TEST_F(GenerateStreamTest, testChunkedPrefillReturnsOnlyCommittedTokenProbabilities) {
    GenerateStreamBuilder builder;
    for (auto mode : {ReturnAllProbsMode::DEFAULT, ReturnAllProbsMode::ORIGINAL}) {
        for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
            ChunkedInputConfigurer configure =
                mode == ReturnAllProbsMode::DEFAULT
                    ? +[](GenerateInput&, GenerateConfig& c) { c.return_all_probs = ReturnAllProbsMode::DEFAULT; }
                    : +[](GenerateInput&, GenerateConfig& c) { c.return_all_probs = ReturnAllProbsMode::ORIGINAL; };
            auto stream = builder.createChunkedContextStream(makeInputIds(18), role, 8, configure);
            ASSERT_TRUE(!stream->hasError() && stream->chunkedPrefillEnabled());
            stream->generateConfig()->is_streaming = true; stream->generateConfig()->max_new_tokens = 2;
            markRunning(stream);
            for (int chunk = 0; chunk < 2; ++chunk) {
                ASSERT_TRUE(stream->isMiddleChunk());
                updateOneToken(stream, 100);
                EXPECT_EQ(stream->seqLength(), 18); EXPECT_FALSE(stream->hasOutput());
            }
            ASSERT_TRUE(stream->isLastChunk());
            for (int step = 0; step < 2; ++step) {
                auto probs = torch::zeros({1, 1024}, torch::kFloat32);
                probs[0][101 + step] = 0.75f; probs[0][99] = 0.25f;
                StreamUpdateInfo update{torch::full({1, 1}, 101 + step, torch::kInt32), 1, {}, {}, {}, {}, probs, {}, {}, {}};
                stream->update(update);
                auto result = stream->nextOutput(100);
                ASSERT_TRUE(result.ok());
                const auto& out = result.value().generate_outputs[0];
                EXPECT_EQ(out.output_ids.item<int32_t>(), 101 + step);
                EXPECT_TRUE(out.aux_info.all_probs.has_value() && torch::equal(*out.aux_info.all_probs, update.all_probs));
                EXPECT_EQ(out.finished, step == 1);
            }
        }
    }
}

TEST_F(GenerateStreamTest, testLastWorkerReleaseCancelsCaptureAfterCallerDropsStream) {
    GenerateStreamBuilder         builder;
    auto                          stream      = builder.createContextStream({1, 2});
    std::weak_ptr<GenerateStream> weak_stream = stream;
    std::promise<void>            worker_ready;
    std::promise<void>            release_worker;
    std::promise<void>            callback_entered;
    std::promise<void>            release_callback;
    auto                          worker_ready_future     = worker_ready.get_future();
    auto                          callback_entered_future = callback_entered.get_future();
    auto                          release_callback_future = release_callback.get_future();
    std::atomic<int>              cancellation_count{0};
    std::atomic<bool>             callback_resumed{false};
    std::thread::id               cancellation_thread;
    auto                          reservation = std::make_shared<HiddenStateCaptureReservation>([&]() noexcept {
        ++cancellation_count;
        cancellation_thread = std::this_thread::get_id();
        callback_entered.set_value();
        callback_resumed = release_callback_future.wait_for(std::chrono::seconds(30)) == std::future_status::ready;
    });
    stream->setHiddenStateCaptureReservation(reservation);
    stream->incPendingAsyncBookkeeping();
    stream->markDeferredRelease();
    std::thread worker([stream, &worker_ready, ready = release_worker.get_future()]() mutable {
        worker_ready.set_value();
        ready.wait();
        stream->decPendingAsyncBookkeepingAndMaybeRelease();
        EXPECT_FALSE(stream->hasPendingAsyncBookkeeping());
        EXPECT_FALSE(stream->isDeferredReleasePending());
    });
    const auto  worker_id = worker.get_id();
    EXPECT_EQ(worker_ready_future.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    stream.reset();
    EXPECT_FALSE(weak_stream.expired());
    release_worker.set_value();
    const auto entered = callback_entered_future.wait_for(std::chrono::seconds(5));
    EXPECT_EQ(entered, std::future_status::ready);

    // cancel() must release the token lock before invoking the callback: a
    // second caller can finish while the worker callback is still blocked.
    auto repeated_cancel = std::async(std::launch::async, [reservation] { reservation->cancel(); });
    EXPECT_EQ(repeated_cancel.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    release_callback.set_value();
    worker.join();
    repeated_cancel.get();
    EXPECT_TRUE(callback_resumed.load());
    EXPECT_EQ(cancellation_count.load(), 1);
    EXPECT_EQ(cancellation_thread, worker_id);
    EXPECT_FALSE(reservation->active());
    EXPECT_TRUE(weak_stream.expired());
    reservation.reset();
    EXPECT_EQ(cancellation_count.load(), 1);
}
TEST_F(GenerateStreamTest, testChunkedPrefillActivationGates) {
    GenerateStreamBuilder builder;
    const auto            input_ids = makeInputIds(9);

    struct RoleCase {
        const char* name;
        RoleType    role;
        bool        enabled;
    };
    const RoleCase role_cases[] = {{"prefill", RoleType::PREFILL, true},
                                   {"pdfusion", RoleType::PDFUSION, true},
                                   {"decode", RoleType::DECODE, false}};
    for (const auto& test_case : role_cases) {
        SCOPED_TRACE(test_case.name);
        auto stream = builder.createChunkedContextStream(input_ids, test_case.role);
        EXPECT_EQ(stream->chunkedPrefillEnabled(), test_case.enabled);

        auto prefill_only = builder.createChunkedContextStream(
            input_ids, test_case.role, /*chunk_size=*/8, [](GenerateInput&, GenerateConfig& config) {
                config.max_new_tokens = 0;
            });
        EXPECT_FALSE(prefill_only->hasError());
        EXPECT_EQ(prefill_only->chunkedPrefillEnabled(), test_case.enabled);
    }

    GenerateStreamBuilder capture_builder;
    capture_builder.enableHiddenStateCapture();
    for (const auto role : {RoleType::PREFILL, RoleType::PDFUSION}) {
        auto capture_prefill_only = capture_builder.createChunkedContextStream(
            input_ids, role, /*chunk_size=*/8, [](GenerateInput&, GenerateConfig& config) {
                config.max_new_tokens = 0;
            });
        EXPECT_FALSE(capture_prefill_only->hasError());
        EXPECT_EQ(capture_prefill_only->curBlocksNum(), 0);
        EXPECT_TRUE(capture_prefill_only->chunkedPrefillEnabled());
        EXPECT_FALSE(capture_prefill_only->isHiddenStateCaptureCandidate());

        auto capture_generation = capture_builder.createChunkedContextStream(
            input_ids, role, /*chunk_size=*/8, [](GenerateInput&, GenerateConfig& config) {
                config.max_new_tokens        = 1;
                config.capture_hidden_states = true;
                config.reuse_cache           = false;
            });
        EXPECT_FALSE(capture_generation->hasError());
        EXPECT_EQ(capture_generation->curBlocksNum(), 0);
        EXPECT_TRUE(capture_generation->chunkedPrefillEnabled());
        EXPECT_FALSE(capture_generation->isHiddenStateCaptureCandidate());
    }

    auto non_chunked_prefill_only = capture_builder.createChunkedContextStream(
        input_ids, RoleType::PREFILL, /*chunk_size=*/0, [](GenerateInput&, GenerateConfig& config) {
            config.max_new_tokens = 0;
        });
    EXPECT_FALSE(non_chunked_prefill_only->hasError());
    EXPECT_FALSE(non_chunked_prefill_only->chunkedPrefillEnabled());
    EXPECT_TRUE(non_chunked_prefill_only->isHiddenStateCaptureCandidate());

    auto fake_prefill_only = capture_builder.createChunkedContextStream(
        input_ids, RoleType::PREFILL, /*chunk_size=*/8, [](GenerateInput& input, GenerateConfig& config) {
            input.fake_query      = true;
            config.max_new_tokens = 0;
        });
    EXPECT_FALSE(fake_prefill_only->hasError());
    EXPECT_FALSE(fake_prefill_only->chunkedPrefillEnabled());

    struct RejectionCase {
        const char*            name;
        ChunkedInputConfigurer configure;
    };
    const std::vector<RejectionCase> rejection_cases{
        {"force_batch",
         [](GenerateInput& input, GenerateConfig&) {
             input.group_id   = 1;
             input.group_size = 1;
         }},
        {"num_beams", [](GenerateInput&, GenerateConfig& config) { config.num_beams = 2; }},
        {"return_logits", [](GenerateInput&, GenerateConfig& config) { config.return_logits = true; }},
        {"return_prompt_logits", [](GenerateInput&, GenerateConfig& config) { config.return_prompt_logits = true; }},
        {"calculate_loss", [](GenerateInput&, GenerateConfig& config) { config.calculate_loss = 1; }},
        {"return_hidden_states", [](GenerateInput&, GenerateConfig& config) { config.return_hidden_states = true; }},
        {"return_all_hidden_states",
         [](GenerateInput&, GenerateConfig& config) { config.return_all_hidden_states = true; }},
        {"custom_output", [](GenerateInput& input, GenerateConfig&) { input.custom_output_token_position = 3; }},
        {"multimodal",
         [](GenerateInput& input, GenerateConfig&) {
             input.multimodal_features = std::vector<torch::Tensor>{torch::Tensor()};
         }},
    };
    for (const auto& test_case : rejection_cases) {
        SCOPED_TRACE(test_case.name);
        auto stream =
            builder.createChunkedContextStream(input_ids, RoleType::PREFILL, /*chunk_size=*/8, test_case.configure);
        EXPECT_FALSE(stream->chunkedPrefillEnabled());
        EXPECT_EQ(stream->stopReason(), "chunked prefill incompatible: " + std::string(test_case.name));
    }

    auto non_chunked_force_batch_stream = builder.createChunkedContextStream(input_ids,
                                                                             RoleType::PREFILL,
                                                                             /*chunk_size=*/0,
                                                                             [](GenerateInput& input, GenerateConfig&) {
                                                                                 input.group_id   = 1;
                                                                                 input.group_size = 1;
                                                                             });
    ASSERT_FALSE(non_chunked_force_batch_stream->chunkedPrefillEnabled());
    ASSERT_FALSE(non_chunked_force_batch_stream->hasError());
}

namespace {
thread_local std::function<void()> terminal_materialize_hook;

std::unique_ptr<at::ObserverContext> observeTerminalMaterialization(const at::RecordFunction& fn) {
    if (std::string(fn.name()).find("output.materialize_terminal(") == 0 && terminal_materialize_hook) {
        terminal_materialize_hook();
    }
    return nullptr;
}

std::shared_ptr<NormalGenerateStream> makeTerminalTestStream() {
    auto stream =
        std::dynamic_pointer_cast<NormalGenerateStream>(GenerateStreamBuilder().createComplexContextStream({1, 2, 3}));
    stream->generateConfig()->reuse_cache    = false;
    stream->generateConfig()->max_new_tokens = 2;
    stream->generateConfig()->min_new_tokens = 2;
    stream->generateConfig()->ignore_eos     = true;
    stream->generate_status_->status.store(StreamState::RUNNING);
    return stream;
}

void publishTerminalTestOutput(const std::shared_ptr<NormalGenerateStream>& stream,
                               const torch::Tensor&                         scores = torch::Tensor()) {
    stream->step();
    stream->update(StreamUpdateInfo{.new_tokens     = torch::tensor({11, 12, 21, 22}, torch::kInt32).reshape({2, 2}),
                                    .num_new_tokens = 2,
                                    .cum_log_probs  = scores});
}
}  // namespace

TEST_F(GenerateStreamTest, terminalSnapshotOwnsSuffixScoresAndMetadataAfterStreamDestruction) {
    auto stream = makeTerminalTestStream();
    auto scores = torch::tensor({-1.0f, -2.0f});
    stream->speculative_verified_draft_tokens_ = 7;
    publishTerminalTestOutput(stream, scores);
    ASSERT_TRUE(stream->hasOutput());
    ASSERT_TRUE(stream->generate_outputs_.front().generate_outputs.empty());
    auto result = stream->nextOutputForRpc();
    ASSERT_TRUE(result.ok());
    auto snapshot = result.value().batched_output;
    ASSERT_NE(snapshot, nullptr);
    EXPECT_EQ(snapshot->output_ids.sizes(), torch::IntArrayRef({2, 1, 2}));
    EXPECT_TRUE(snapshot->output_ids.is_contiguous());
    EXPECT_EQ(snapshot->output_ids.storage().nbytes(), 4 * sizeof(int32_t));
    EXPECT_EQ(snapshot->cum_log_probs.storage().nbytes(), 2 * sizeof(float));
    EXPECT_EQ(snapshot->aux_info.input_len, 3);
    EXPECT_EQ(snapshot->aux_info.output_len, 2);
    EXPECT_EQ(snapshot->aux_info.step_output_len, 2);
    EXPECT_EQ(snapshot->aux_info.speculative_verified_draft_tokens, 7);
    // Force alias mutation to prove no subsequent stream/sampler state is read.
    stream->completeTokenIds().fill_(99);
    scores.fill_(-99.0f);
    stream->resetBeginTime(0);
    stream->generateConfig()->max_new_tokens = 100;
    auto done                                = stream->nextOutputForRpc();
    ASSERT_FALSE(done.ok());
    EXPECT_EQ(done.status().code(), ErrorCode::FINISHED);
    std::weak_ptr<NormalGenerateStream> weak = stream;
    stream.reset();
    EXPECT_TRUE(weak.expired());
    EXPECT_TRUE(torch::equal(snapshot->output_ids.flatten(), torch::tensor({11, 12, 21, 22}, torch::kInt32)));
    EXPECT_TRUE(torch::equal(snapshot->cum_log_probs, torch::tensor({-1.0f, -2.0f})));
    EXPECT_EQ(snapshot->aux_info.output_len, 2);
}

TEST_F(GenerateStreamTest, terminalSnapshotCompactsStridedScoresWithoutChangingShape) {
    auto stream = makeTerminalTestStream();
    auto scores = torch::tensor({-1.0f, -2.0f, -3.0f, -4.0f}).reshape({2, 2}).transpose(0, 1);
    ASSERT_FALSE(scores.is_contiguous());
    publishTerminalTestOutput(stream, scores);
    auto result = stream->nextOutputForRpc();
    ASSERT_TRUE(result.ok());
    ASSERT_TRUE(result.value().batched_output);
    const auto& snapshot = result.value().batched_output->cum_log_probs;
    EXPECT_TRUE(snapshot.is_contiguous());
    EXPECT_EQ(snapshot.sizes(), scores.sizes());
    EXPECT_TRUE(torch::equal(snapshot, scores));
}

TEST_F(GenerateStreamTest, terminalCompatibilityMaterializesAfterUnlockAndAllowsKvRelease) {
    auto       stream             = makeTerminalTestStream();
    auto       cache              = stream->stream_cache_resource_->resourceContext().cache_manager;
    const auto free_blocks_before = cache->freeBlocksNum();
    ASSERT_TRUE(stream->initKVBlock().ok());
    ASSERT_LT(cache->freeBlocksNum(), free_blocks_before);
    publishTerminalTestOutput(stream, torch::tensor({-1.0f, -2.0f}));
    std::promise<void> packaging_started, resume;
    auto               entered  = packaging_started.get_future();
    auto               proceed  = resume.get_future().share();
    auto               consumer = std::async(std::launch::async, [stream, &packaging_started, proceed] {
        terminal_materialize_hook = [&] {
            packaging_started.set_value();
            proceed.wait();
        };
        const auto callback = at::addThreadLocalCallback(at::RecordFunctionCallback(observeTerminalMaterialization));
        auto       result = stream->nextOutput();
        at::removeCallback(callback);
        terminal_materialize_hook = {};
        return result;
    });
    const bool         started  = entered.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    EXPECT_TRUE(started);
    bool unlocked = false;
    if (started) {
        unlocked = stream->mutex_->try_lock();
        EXPECT_TRUE(unlocked);
        if (unlocked)
            stream->mutex_->unlock();
        // A paused consumer must not retain a KV usage claim or stop scheduling.
        EXPECT_FALSE(stream->hasPendingAsyncBookkeeping());
        if (unlocked) {
            EXPECT_EQ(stream->moveToNext(), StreamState::FINISHED);
            EXPECT_TRUE(stream->stream_cache_resource_->isResourceReleased());
            EXPECT_EQ(cache->freeBlocksNum(), free_blocks_before);
        }
    }
    resume.set_value();
    waitForConsumer(consumer, stream);
    auto result = consumer.get();
    ASSERT_TRUE(result.ok());
    EXPECT_FALSE(result.value().batched_output);
    ASSERT_EQ(result.value().generate_outputs.size(), 2);
    EXPECT_TRUE(torch::equal(result.value().generate_outputs[1].output_ids,
                             torch::tensor({21, 22}, torch::kInt32).reshape({1, 2})));
    EXPECT_TRUE(result.value().generate_outputs[0].finished);
    EXPECT_EQ(stream->nextOutput().status().code(), ErrorCode::FINISHED);
}

TEST_F(GenerateStreamTest, terminalRpcConsumerWakesAndDrainsSnapshotBeforeFinished) {
    auto stream   = makeTerminalTestStream();
    auto consumer = std::async(std::launch::async, [stream] { return stream->nextOutputForRpc(); });
    publishTerminalTestOutput(stream);
    waitForConsumer(consumer, stream);
    auto result = consumer.get();
    ASSERT_TRUE(result.ok());
    ASSERT_TRUE(result.value().batched_output);
    EXPECT_EQ(result.value().batched_output->output_ids.numel(), 4);
    EXPECT_EQ(stream->nextOutputForRpc().status().code(), ErrorCode::FINISHED);
}

TEST_F(GenerateStreamTest, terminalSnapshotKeepsErrorPrecedenceAndFirstError) {
    for (const auto error : {ErrorCode::CANCELLED, ErrorCode::EXECUTION_EXCEPTION}) {
        auto stream = makeTerminalTestStream();
        publishTerminalTestOutput(stream);
        stream->reportError(error, "terminal error");
        stream->reportError(ErrorCode::GENERATE_TIMEOUT, "later error");
        EXPECT_EQ(stream->nextOutputForRpc().status().code(), error);
        EXPECT_TRUE(stream->hasOutput());
    }
}

TEST_F(GenerateStreamTest, terminalSnapshotPreservesMixedQueueOrder) {
    auto stream = makeTerminalTestStream();
    {
        std::lock_guard<std::mutex> lock(*stream->mutex_);
        GenerateOutputs             preceding;
        preceding.request_id = 987;
        stream->enqueueGenerateOutput(std::move(preceding));
    }
    publishTerminalTestOutput(stream);
    auto first = stream->nextOutputForRpc();
    ASSERT_TRUE(first.ok());
    EXPECT_EQ(first.value().request_id, 987);
    EXPECT_FALSE(first.value().batched_output);
    auto last = stream->nextOutputForRpc();
    ASSERT_TRUE(last.ok());
    EXPECT_TRUE(last.value().batched_output);
    EXPECT_EQ(stream->nextOutputForRpc().status().code(), ErrorCode::FINISHED);
}

TEST_F(GenerateStreamTest, terminalSnapshotKeepsZeroBeamResultsOnMaterializedPath) {
    auto stream = makeTerminalTestStream();
    publishTerminalTestOutput(stream);
    ASSERT_TRUE(stream->canDeferTerminalOutput(StreamUpdateInfo{}));
    stream->generateConfig()->variable_num_beams = {2, 0};
    ASSERT_EQ(stream->currentBatchSize(), 0);
    EXPECT_FALSE(stream->canDeferTerminalOutput(StreamUpdateInfo{}));
}

TEST_F(GenerateStreamTest, terminalSnapshotRetainsCompatibilityForStreamingAndOptionalOutputs) {
    for (int mode = 0; mode < 4; ++mode) {
        auto stream = makeTerminalTestStream();
        if (mode == 0)
            stream->generateConfig()->is_streaming = true;
        if (mode == 1)
            stream->generateConfig()->return_logits = true;
        if (mode == 2)
            stream->generateConfig()->return_hidden_states = true;
        if (mode == 3)
            stream->generateConfig()->pd_separation = true;
        // Eligibility can be checked without exercising a PD network handoff.
        stream->finished_ = true;
        EXPECT_FALSE(stream->canDeferTerminalOutput(StreamUpdateInfo{}));
        if (mode < 3) {
            publishTerminalTestOutput(stream);
            auto result = stream->nextOutputForRpc();
            ASSERT_TRUE(result.ok());
            EXPECT_FALSE(result.value().batched_output);
            EXPECT_EQ(result.value().generate_outputs.size(), 2);
        }
    }
}

TEST_F(GenerateStreamTest, P2PRequestDeadlineDoesNotRestartWithStreamBeginTime) {
    auto builder = GenerateStreamBuilder();
    auto stream  = builder.createMockStream({1, 2, 3}, 1001);
    const int64_t deadline_ms = autil::TimeUtility::currentTimeInMicroSeconds() / 1000 + 1000;
    stream->generate_input_->request_deadline_ms = deadline_ms;
    stream->resetBeginTime((deadline_ms + 5000) * 1000);
    EXPECT_EQ(stream->deadlineMs(), deadline_ms);
}

TEST_F(GenerateStreamTest, importedPrefillMetricsAddToLocalCountersBeforeFirstOutput) {
    auto config                       = std::make_shared<GenerateConfig>();
    config->frontend_metric_streaming = true;
    auto stream                       = GenerateStreamBuilder().createContextStream({1}, config);
    stream->addFrontendContextExecuteMetrics(7, 3, 5);
    stream->mergePrefillFrontendContextMetrics(13, 17, 19, 23);
    EXPECT_EQ(stream->frontendContextTokenNum(), 16);
    EXPECT_EQ(stream->frontendContextTokenNumWithCache(), 22);
    EXPECT_EQ(stream->frontendContextExecuteTimeUs(), 26);
    EXPECT_EQ(stream->frontendContextExecuteTimeWithCacheUs(), 30);
}

}  // namespace rtp_llm
