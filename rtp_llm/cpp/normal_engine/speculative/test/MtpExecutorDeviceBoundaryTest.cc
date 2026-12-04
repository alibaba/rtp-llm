#include "gtest/gtest.h"

#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/CacheConfigCreator.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/cuda_graph/cuda_graph_device_shims.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/cpp/normal_engine/NormalGenerateStream.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpCompute.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpExecutor.h"
#include "rtp_llm/cpp/utils/DeviceTensorUtils.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/CacheStoreAsyncWriter.h"

namespace py = pybind11;

namespace rtp_llm {
namespace {

std::vector<int32_t> toInt32Vec(const torch::Tensor& tensor) {
    auto cpu = tensor.cpu().to(torch::kInt32).contiguous();
    return std::vector<int32_t>(cpu.data_ptr<int32_t>(), cpu.data_ptr<int32_t>() + cpu.numel());
}

GenerateStreamPtr makeStream(const std::vector<int32_t>& tokens, const GenerateConfig& cfg, bool with_hidden = false) {
    ModelConfig model_config;
    model_config.max_seq_len                  = 128;
    model_config.vocab_size                   = 32;
    model_config.num_layers                   = 1;
    model_config.hidden_size                  = 4;
    model_config.attn_config.tokens_per_block = 16;

    auto query             = std::make_shared<GenerateInput>();
    query->input_ids       = torch::tensor(tokens, torch::kInt32);
    query->generate_config = std::make_shared<GenerateConfig>(cfg);
    auto stream            = std::make_shared<NormalGenerateStream>(
        query, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
    stream->setScoreLen(4);

    auto sp_buf          = std::make_shared<SpeculativeExecutorStreamOutput>();
    sp_buf->propose_step = 3;
    sp_buf->tokens       = torch::tensor({tokens.back(), 10}, torch::kInt32).reshape({1, 2});
    if (with_hidden) {
        sp_buf->hidden_states = torch::ones({1, 4}, torch::kBFloat16);
    }
    stream->setSPOutputBuffer(sp_buf);
    return stream;
}

TEST(MtpExecutorDeviceBoundaryTest, IsAllGreedySpeculativeBatchChecksAndDefaultReturnAllProbsTrap) {
    GptModelInputs fake_free_input;
    fake_free_input.is_fake_stream = false;

    GenerateConfig greedy_cfg;
    greedy_cfg.top_k       = 1;
    greedy_cfg.temperature = 1.0f;
    auto greedy_stream     = makeStream({1, 2, 3}, greedy_cfg);
    // Simulate MtpExecutor::prepareStreams() unconditionally setting ReturnAllProbsMode::DEFAULT.
    greedy_stream->setReturnAllProbs(ReturnAllProbsMode::DEFAULT);

    // Must still be eligible when generateConfig->return_all_probs == NONE and stream != ORIGINAL.
    EXPECT_TRUE(MtpExecutor::isAllGreedySpeculativeBatch(
        {greedy_stream}, fake_free_input, /*warm_up=*/false, /*spec_logits_processor_present=*/false, /*is_tp_rank0=*/true));

    // If generateConfig->return_all_probs != NONE or stream == ORIGINAL -> disallowed.
    GenerateConfig all_probs_cfg = greedy_cfg;
    all_probs_cfg.return_all_probs = ReturnAllProbsMode::ORIGINAL;
    auto all_probs_stream          = makeStream({1, 2}, all_probs_cfg);
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch(
        {all_probs_stream}, fake_free_input, false, false, true));

    greedy_stream->setReturnAllProbs(ReturnAllProbsMode::ORIGINAL);
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch(
        {greedy_stream}, fake_free_input, false, false, true));
    greedy_stream->setReturnAllProbs(ReturnAllProbsMode::DEFAULT);

    // Non-greedy temperature / top_k -> disallowed.
    GenerateConfig stochastic_cfg;
    stochastic_cfg.top_k       = 0;
    stochastic_cfg.temperature = 0.7f;
    stochastic_cfg.do_sample   = true;
    auto stochastic_stream     = makeStream({1, 2}, stochastic_cfg);
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch(
        {greedy_stream, stochastic_stream}, fake_free_input, false, false, true));

    // Return logprobs / warm_up / fake / spec_logits / rank != 0 -> disallowed.
    GenerateConfig logprobs_cfg = greedy_cfg;
    logprobs_cfg.return_logprobs = true;
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch(
        {makeStream({1, 2}, logprobs_cfg)}, fake_free_input, false, false, true));
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch({greedy_stream}, fake_free_input, true, false, true));
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch({greedy_stream}, fake_free_input, false, true, true));
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch({greedy_stream}, fake_free_input, false, false, false));

    GptModelInputs fake_input;
    fake_input.is_fake_stream = true;
    EXPECT_FALSE(MtpExecutor::isAllGreedySpeculativeBatch({greedy_stream}, fake_input, false, false, true));
}

TEST(MtpExecutorDeviceBoundaryTest, VerifyGreedySpeculativeTokensPartialFullAndZeroMatchParity) {
    GenerateConfig cfg;
    cfg.top_k   = 1;
    auto s0     = makeStream({1}, cfg);
    auto s1     = makeStream({2}, cfg);
    auto s2     = makeStream({3}, cfg);

    // propose_step = 3 -> draft_tokens_2d [3, 3], target_tokens_1d [3 * 4]
    auto draft_tokens_2d = torch::tensor(
        {
            {10, 20, 30},  // row 0: rejects at k=0 (target 99 != 10) -> accept [99], len=1
            {11, 22, 33},  // row 1: accepts k=0 (11), rejects k=1 (88 != 22) -> accept [11, 88], len=2
            {12, 23, 34},  // row 2: full match + bonus 77 -> accept [12, 23, 34, 77], len=4
        },
        torch::kInt32);
    auto target_tokens_1d = torch::tensor(
        {
            99, 100, 101, 102,
            11, 88,  103, 104,
            12, 23,  34,  77,
        },
        torch::kInt32);

    auto out = MtpExecutor::verifyGreedySpeculativeTokens({s0, s1, s2}, draft_tokens_2d, target_tokens_1d, /*propose_step=*/3);
    ASSERT_TRUE(out.accept_len_cpu.defined());
    ASSERT_TRUE(out.accept_tokens_cpu.defined());
    EXPECT_EQ(toInt32Vec(out.accept_len_cpu), (std::vector<int32_t>{1, 2, 4}));
    EXPECT_EQ(toInt32Vec(out.accept_tokens_cpu),
              (std::vector<int32_t>{
                  99, 0,  0,  0,
                  11, 88, 0,  0,
                  12, 23, 34, 77,
              }));
}

TEST(MtpExecutorDeviceBoundaryTest, GatherDecodeModelInputSkipsHiddenStatesWhenRequested) {
    ModelConfig model_config;
    model_config.max_seq_len                  = 128;
    model_config.vocab_size                   = 32;
    model_config.num_layers                   = 1;
    model_config.hidden_size                  = 4;
    model_config.attn_config.tokens_per_block = 16;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig prof_cfg;
    auto                        cache_cfg = test::makeSimpleMhaCacheConfig(1, 4, 16, TYPE_BF16, 1, 4);
    SpeculativeExecutionConfig  sp_cfg;
    sp_cfg.type              = SP_TYPE_MTP;
    sp_cfg.gen_num_per_cycle = 3;
    MtpBatchStreamProcessor processor(model_config, pd_sep_config, prof_cfg, cache_cfg, sp_cfg, /*warm_up=*/false);

    GenerateConfig cfg;
    cfg.top_k                 = 1;
    auto stream_without_hidden = makeStream({5, 6, 7}, cfg, /*with_hidden=*/false);
    auto stream_with_hidden    = makeStream({5, 6, 7}, cfg, /*with_hidden=*/true);

    // Without gather_hidden=false, stream_groups without sp_output_buffer->hidden_states would fail gatherHiddenStates.
    StreamGroups no_hidden_groups({stream_without_hidden});
    TensorHolder holder;
    auto         res_skip = processor.gatherDecodeModelInput(no_hidden_groups, holder, /*gather_hidden=*/false);
    ASSERT_TRUE(res_skip.ok()) << res_skip.status().ToString();
    EXPECT_FALSE(res_skip.value().last_hidden_states.defined());

    StreamGroups with_hidden_groups({stream_with_hidden});
    auto         res_keep = processor.gatherDecodeModelInput(with_hidden_groups, holder, /*gather_hidden=*/true);
    ASSERT_TRUE(res_keep.ok()) << res_keep.status().ToString();
    EXPECT_TRUE(res_keep.value().last_hidden_states.defined());
    EXPECT_EQ(res_keep.value().last_hidden_states.sizes(), (std::vector<int64_t>{1, 4}));
}

TEST(MtpExecutorDeviceBoundaryTest, TargetVerifySamplingHintPreservesHiddenStatesWhenNotUsingFusedDraftTail) {
    // When fused commit+propose runs on device, wire hidden transfer can be skipped
    // (require_all_hidden_states == false).
    const auto fused_hint = MtpExecutor::computeTargetVerifySamplingHint(
        /*supports_device_lm_head=*/true,
        /*supports_device_sampling=*/true,
        /*all_greedy_spec_batch=*/true,
        /*will_use_fused_draft_tail=*/true);
    EXPECT_TRUE(fused_hint.compute_lm_head);
    EXPECT_TRUE(fused_hint.return_sampled_tokens);
    EXPECT_FALSE(fused_hint.require_all_hidden_states);

    // When !will_use_fused_draft_tail (e.g., DSpARK is_block_draft_, maxBatchSize() > 1,
    // tp_size > 1, or draft without supportsFusedMtpCommitAndPropose()), wire hidden MUST be
    // preserved (require_all_hidden_states == true) even when supports_device_lm_head()
    // and supports_device_sampling() are true.
    const auto non_fused_hint = MtpExecutor::computeTargetVerifySamplingHint(
        /*supports_device_lm_head=*/true,
        /*supports_device_sampling=*/true,
        /*all_greedy_spec_batch=*/true,
        /*will_use_fused_draft_tail=*/false);
    EXPECT_TRUE(non_fused_hint.compute_lm_head);
    EXPECT_TRUE(non_fused_hint.return_sampled_tokens);
    EXPECT_TRUE(non_fused_hint.require_all_hidden_states);

    // Non-greedy or missing device LM head disables device LM head / sampling,
    // while non-fused draft still requires hidden states when device LM head runs.
    const auto host_lm_head_hint = MtpExecutor::computeTargetVerifySamplingHint(
        /*supports_device_lm_head=*/false,
        /*supports_device_sampling=*/false,
        /*all_greedy_spec_batch=*/false,
        /*will_use_fused_draft_tail=*/false);
    EXPECT_FALSE(host_lm_head_hint.compute_lm_head);
    EXPECT_FALSE(host_lm_head_hint.return_sampled_tokens);
}

TEST(MtpExecutorDeviceBoundaryTest, ExpandTargetVerifyPositionIdsFromBaseAndAssembleVerifyExpandsPerStep) {
    ModelConfig model_config;
    model_config.max_seq_len                  = 128;
    model_config.vocab_size                   = 32;
    model_config.num_layers                   = 1;
    model_config.hidden_size                  = 4;
    model_config.attn_config.tokens_per_block = 16;

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig prof_cfg;
    auto                        cache_cfg = test::makeSimpleMhaCacheConfig(1, 4, 16, TYPE_BF16, 1, 4);
    SpeculativeExecutionConfig  sp_cfg;
    sp_cfg.type              = SP_TYPE_MTP;
    sp_cfg.gen_num_per_cycle = 3;
    MtpBatchStreamProcessor processor(model_config, pd_sep_config, prof_cfg, cache_cfg, sp_cfg, /*warm_up=*/false);

    // 1D position IDs: 2 streams with base positions [10, 20], propose_step = 3 -> 2 * (3 + 1) = 8.
    GptModelInputs async_verify_input;
    async_verify_input.combo_tokens      = torch::tensor({1, 2, 3, 4, 5, 6, 7, 8}, torch::kInt32);
    async_verify_input.input_lengths     = torch::tensor({4, 4}, torch::kInt32);
    async_verify_input.combo_position_ids = torch::tensor({10, 20}, torch::kInt32);

    processor.expandTargetVerifyPositionIdsFromBase(async_verify_input);
    ASSERT_TRUE(async_verify_input.combo_position_ids.defined());
    EXPECT_EQ(toInt32Vec(async_verify_input.combo_position_ids),
              (std::vector<int32_t>{10, 11, 12, 13, 20, 21, 22, 23}));

    // Multi-dimensional position IDs (e.g. index_factor = 3): preserves strides per token.
    auto factor3_model_config                                 = model_config;
    factor3_model_config.attn_config.rope_config.index_factor = 3;
    MtpBatchStreamProcessor factor3_processor(
        factor3_model_config, pd_sep_config, prof_cfg, cache_cfg, sp_cfg, /*warm_up=*/false);

    GptModelInputs factor3_input;
    factor3_input.combo_tokens       = torch::tensor({1, 2, 3, 4, 5, 6, 7, 8}, torch::kInt32);
    factor3_input.input_lengths      = torch::tensor({4, 4}, torch::kInt32);
    factor3_input.combo_position_ids = torch::tensor({10, 100, 1000, 20, 200, 2000}, torch::kInt32);

    factor3_processor.expandTargetVerifyPositionIdsFromBase(factor3_input);
    ASSERT_TRUE(factor3_input.combo_position_ids.defined());
    EXPECT_EQ(toInt32Vec(factor3_input.combo_position_ids),
              (std::vector<int32_t>{
                  10, 100, 1000, 11, 101, 1001, 12, 102, 1002, 13, 103, 1003,
                  20, 200, 2000, 21, 201, 2001, 22, 202, 2002, 23, 203, 2003,
              }));

    // Verify expandTargetVerifyPositionIds (used by assemble_verify_from_proposals) also expands 1-step base.
    GenerateConfig cfg;
    cfg.top_k = 1;
    auto s0   = makeStream({1, 2, 3}, cfg);
    auto s1   = makeStream({4, 5, 6, 7}, cfg);
    StreamGroups verify_groups({s0, s1});

    GptModelInputs assemble_input;
    assemble_input.combo_tokens       = torch::tensor({1, 2, 3, 4, 5, 6, 7, 8}, torch::kInt32);
    assemble_input.input_lengths      = torch::tensor({4, 4}, torch::kInt32);
    assemble_input.combo_position_ids = torch::tensor({3, 7}, torch::kInt32);
    processor.expandTargetVerifyPositionIds(verify_groups, assemble_input);
    ASSERT_TRUE(assemble_input.combo_position_ids.defined());
    // Verify expandTargetVerifyPositionIds (used by assemble_verify_from_proposals):
    // s0 has 3 input tokens (next pos 2), s1 has 4 input tokens (next pos 3).
    EXPECT_EQ(toInt32Vec(assemble_input.combo_position_ids),
              (std::vector<int32_t>{2, 3, 4, 5, 3, 4, 5, 6}));
}

TEST(MtpExecutorDeviceBoundaryTest, DSparkDrainGuardAndWriterCycleAfterTargetSuccessDraftThrow) {
    class WriterModelBase: public ModelBase {
    public:
        explicit WriterModelBase(std::shared_ptr<CacheStoreAsyncWriter> writer): writer_(std::move(writer)) {}

        GptModelOutputs forward(const GptModelInputs&) override {
            return {};
        }

        std::string waitCacheStorePublication() override {
            if (!writer_) {
                return {};
            }
            ++wait_calls;
            try {
                writer_->waitStoreCompletions();
                return {};
            } catch (const std::exception& e) {
                return e.what();
            }
        }

        int wait_calls = 0;

    private:
        std::shared_ptr<CacheStoreAsyncWriter> writer_;
    };

    auto target_writer = std::make_shared<CacheStoreAsyncWriter>();
    auto draft_writer  = std::make_shared<CacheStoreAsyncWriter>();
    WriterModelBase target_model(target_writer);
    WriterModelBase draft_model(draft_writer);

    // Case 1: target finishes tracked cache-store submissions, then draft throws ModelRequestError.
    // Leaving DSparkCacheStoreDrainGuard armed on ModelRequestError exit drains target_writer
    // (and safely no-ops on idle draft_writer), so the next writer->init(true) does not abort.
    bool caught_draft_error = false;
    try {
        mtp::DSparkCacheStoreDrainGuard guard{/*armed=*/true, &target_model, &draft_model};
        target_writer->init(/*track_store_completions=*/true);
        target_writer->finishSubmissions();
        throw ModelRequestError("injected draft reject");
    } catch (const ModelRequestError&) {
        caught_draft_error = true;
    }
    EXPECT_TRUE(caught_draft_error);
    EXPECT_EQ(target_model.wait_calls, 1);
    EXPECT_EQ(draft_model.wait_calls, 1);

    // Next forward cycle must initialize cleanly without tripping finished_store_completion_state_ == nullptr.
    target_writer->init(/*track_store_completions=*/true);
    target_writer->finishSubmissions();
    draft_writer->init(/*track_store_completions=*/true);
    draft_writer->finishSubmissions();

    // Case 2: both target and draft finished submissions, then an error unwinds before disarm().
    {
        mtp::DSparkCacheStoreDrainGuard guard{/*armed=*/true, &target_model, &draft_model};
    }
    EXPECT_EQ(target_model.wait_calls, 2);
    EXPECT_EQ(draft_model.wait_calls, 2);

    // Both writers are cleanly drained and ready for another cycle.
    target_writer->init(/*track_store_completions=*/true);
    target_writer->finishSubmissions();
    target_writer->waitStoreCompletions();
    draft_writer->init(/*track_store_completions=*/true);
    draft_writer->finishSubmissions();
    draft_writer->waitStoreCompletions();
}

class MtpExecutorMixedProposalBoundaryTest: public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        rtp_llm::initLogger();
        interpreter_ = std::make_unique<py::scoped_interpreter>();
        py::exec(R"(
import os, sys
sys.path = [p for p in sys.path if not os.path.isdir(os.path.join(p, "nvidia"))]
sys.modules['_hashlib'] = None
import torch
)");
        static py::module_::module_def op_defs_mod_def;
        auto op_defs_mod =
            py::module_::create_extension_module("_op_defs_mtp_boundary_test", nullptr, &op_defs_mod_def);
        torch_ext::registerPyOpDefs(op_defs_mod);
        py::module_::import("sys").attr("modules")["_op_defs_mtp_boundary_test"] = op_defs_mod;
        gil_release_ = std::make_unique<py::gil_scoped_release>();
    }

    static void TearDownTestSuite() {
        gil_release_.reset();
        interpreter_.reset();
    }

    static std::unique_ptr<py::scoped_interpreter> interpreter_;
    static std::unique_ptr<py::gil_scoped_release> gil_release_;
};

std::unique_ptr<py::scoped_interpreter> MtpExecutorMixedProposalBoundaryTest::interpreter_;
std::unique_ptr<py::gil_scoped_release> MtpExecutorMixedProposalBoundaryTest::gil_release_;

TEST_F(MtpExecutorMixedProposalBoundaryTest, MixedCachedProposalAndKvFallbackBatchSlicesMissingSubsetOnly) {
    Weights weights;
    weights.layers.resize(1);
    GptModelDescription description;
    description.data_type                    = DataType::TYPE_BF16;
    description.norm_type                    = NormType::rmsnorm;
    description.attention_conf.head_num      = 1;
    description.attention_conf.kv_head_num   = 1;
    description.attention_conf.size_per_head = 4;

    GptModelInitParams params{weights,
                              description,
                              std::nullopt,
                              /*model_id=*/0,
                              ParallelismConfig{},
                              HWKernelConfig{},
                              ProfilingDebugLoggingConfig{},
                              RuntimeConfig{},
                              ConcurrencyConfig{},
                              SpeculativeExecutionConfig{},
                              /*max_seq_len=*/64,
                              /*hidden_size=*/4,
                              /*cache_manager=*/nullptr,
                              /*mtp_cache_config_index=*/std::nullopt};

    py::object py_draft;
    {
        py::gil_scoped_acquire gil;
        py::dict               ns;
        py::exec(R"(
import torch

class _MixedProposeDraftStub:
    def __init__(self):
        self.propose_calls = []
        self._pending_seed = {(8, 16, 77): torch.ones((1, 4), dtype=torch.bfloat16)}

    def initialize(self, init_resources):
        return True

    def forward(self, inputs, fmha_impl):
        return None

    def mtp_commit_and_propose_batch(self, *args, **kwargs):
        raise AssertionError("not used in propose-only test")

    def mtp_propose_batch(self, seed_tokens, seed_hiddens, kv_block_ids, seq_lens, propose_steps):
        self.propose_calls.append({
            "seed_tokens": seed_tokens.tolist(),
            "seed_hiddens_is_none": seed_hiddens is None,
            "kv_block_ids": kv_block_ids.tolist(),
            "seq_lens": seq_lens.tolist(),
            "propose_steps": int(propose_steps),
        })
        seeds = seed_tokens.tolist()
        kvl = seq_lens.tolist()
        blks = kv_block_ids.tolist()
        for b, s in enumerate(seeds):
            key = (int(blks[b][0]), int(kvl[b]), int(s))
            if key not in self._pending_seed:
                raise ValueError(f"missing pending seed for key={key!r}")
        return torch.tensor([[78, 79] for _ in seeds], dtype=torch.int32)
)",
                 ns);
        py_draft = ns["_MixedProposeDraftStub"]();
    }

    auto draft_model = std::make_unique<PyWrappedModel>(params,
                                                        py_draft,
                                                        /*is_prefill_cuda_graph_mode=*/false,
                                                        /*use_spec_decoding=*/false,
                                                        DSparkModelRole::NONE,
                                                        /*allow_cuda_graph=*/false,
                                                        /*track_cache_store_completion=*/false,
                                                        /*enable_cache_store=*/false);
    ASSERT_TRUE(draft_model->supportsFusedMtpPropose());

    GenerateConfig cfg;
    cfg.top_k       = 1;
    auto stream_a   = makeStream({1, 2}, cfg, /*with_hidden=*/false);  // cached proposal, no hidden
    auto stream_b   = makeStream({3, 4}, cfg, /*with_hidden=*/false);  // kv_fallback_needed, no hidden

    std::unordered_map<int64_t, MtpExecutor::PendingProposalEntry> pending;
    pending[stream_a->streamId()] = MtpExecutor::PendingProposalEntry{
        stream_a, torch::tensor({{11, 12, 13}}, torch::kInt32)};

    auto d0_cpu       = torch::tensor({11, 77}, torch::kInt32);
    auto kv_block_ids = torch::tensor({{1, 2}, {8, 9}}, torch::kInt32);
    auto kv_lens      = torch::tensor({3, 16}, torch::kInt32);

    auto proposals = MtpExecutor::resolveFusedHeadProposals(pending,
                                                          {stream_a, stream_b},
                                                          d0_cpu,
                                                          /*last_hidden_states=*/torch::Tensor(),
                                                          kv_block_ids,
                                                          /*kv_cache_group_tags=*/{},
                                                          kv_lens,
                                                          /*propose_step=*/3,
                                                          draft_model.get());
    EXPECT_EQ(pending.count(stream_a->streamId()), 0u);
    ASSERT_EQ(proposals.sizes(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(toInt32Vec(proposals), (std::vector<int32_t>{11, 12, 13, 77, 78, 79}));

    py::gil_scoped_acquire gil;
    auto calls = draft_model->getPyModel().attr("propose_calls").cast<std::vector<py::dict>>();
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0]["seed_tokens"].cast<std::vector<int32_t>>(), (std::vector<int32_t>{77}));
    EXPECT_TRUE(calls[0]["seed_hiddens_is_none"].cast<bool>());
    EXPECT_EQ(calls[0]["seq_lens"].cast<std::vector<int32_t>>(), (std::vector<int32_t>{16}));
    EXPECT_EQ(calls[0]["propose_steps"].cast<int32_t>(), 2);
}

TEST(MtpExecutorDeviceBoundaryTest, AsyncMtpDeviceStateUsesPreferredDeviceOnCpuAndCuda) {
    ModelConfig model_config;
    model_config.max_seq_len                  = 128;
    model_config.vocab_size                   = 32;
    model_config.num_layers                   = 1;
    model_config.hidden_size                  = 4;
    model_config.has_positional_encoding      = true;
    model_config.attn_config.tokens_per_block = 16;

    auto make_pos_stream = [&](const std::vector<int32_t>& tokens, int32_t sentinel_draft) {
        auto query             = std::make_shared<GenerateInput>();
        query->input_ids       = torch::tensor(tokens, torch::kInt32);
        auto cfg               = std::make_shared<GenerateConfig>();
        cfg->top_k             = 1;
        query->generate_config = cfg;
        auto stream            = std::make_shared<NormalGenerateStream>(
            query, model_config, RuntimeConfig{}, ResourceContext{}, nullptr);
        stream->setIsContextStream(false);
        stream->setScoreLen(3);
        auto sp_buf          = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buf->propose_step = 2;
        sp_buf->tokens       = torch::tensor({tokens.back(), sentinel_draft}, torch::kInt32).reshape({1, 2});
        stream->setSPOutputBuffer(sp_buf);
        return stream;
    };

    const auto dev_i32 = preferredDeviceOptions(torch::kInt32);
#if !USING_CUDA && !USING_ROCM
    ASSERT_TRUE(dev_i32.device().is_cpu());
#endif

    auto s0      = make_pos_stream({1, 2, 3}, /*sentinel_draft=*/888);
    auto s1      = make_pos_stream({4, 5, 6, 7}, /*sentinel_draft=*/999);
    auto s_fresh = make_pos_stream({8, 9, 10}, /*sentinel_draft=*/77);

    GenerateStream::MtpAsyncDeviceState state0;
    state0.accept_tokens_gpu  = torch::tensor({{100, 101}}, dev_i32);
    state0.accept_len_gpu     = torch::tensor({2}, dev_i32);
    state0.propose_tokens_gpu = torch::tensor({{42}}, dev_i32);
    state0.next_seq_len_gpu   = torch::tensor({7}, dev_i32);
    s0->setMtpAsyncDeviceState(std::move(state0));

    GenerateStream::MtpAsyncDeviceState state1;
    state1.accept_tokens_gpu  = torch::tensor({{200, 201}}, dev_i32);
    state1.accept_len_gpu     = torch::tensor({1}, dev_i32);
    state1.propose_tokens_gpu = torch::tensor({{55}}, dev_i32);
    state1.next_seq_len_gpu   = torch::tensor({11}, dev_i32);
    s1->setMtpAsyncDeviceState(std::move(state1));

    // Keeping async bookkeeping pending guarantees any fallback to host state throws.
    s0->incPendingAsyncBookkeeping();
    s1->incPendingAsyncBookkeeping();
    auto pending_guard = std::shared_ptr<void>(nullptr, [s0, s1](void*) {
        s0->decPendingAsyncBookkeepingAndMaybeRelease();
        s1->decPendingAsyncBookkeepingAndMaybeRelease();
    });

    PDSepConfig                 pd_sep_config;
    ProfilingDebugLoggingConfig prof_cfg;
    auto                        cache_cfg = test::makeSimpleMhaCacheConfig(1, 4, 16, TYPE_BF16, 1, 4);
    SpeculativeExecutionConfig  sp_cfg;
    sp_cfg.type              = SP_TYPE_MTP;
    sp_cfg.gen_num_per_cycle = 2;
    MtpBatchStreamProcessor processor(model_config, pd_sep_config, prof_cfg, cache_cfg, sp_cfg, /*warm_up=*/false);

    TensorHolder   holder;
    GptModelInputs steady_input;
    steady_input.input_lengths      = torch::tensor({1, 1}, torch::kInt32);
    steady_input.sequence_lengths   = torch::tensor({99, 99}, torch::kInt32);
    steady_input.combo_position_ids = torch::tensor({99, 99}, torch::kInt32);
    processor.prepareDecodeDraftModelInput(StreamGroups({s0, s1}), steady_input, holder);
    EXPECT_EQ(toInt32Vec(steady_input.combo_tokens), (std::vector<int32_t>{42, 55}));
    EXPECT_EQ(toInt32Vec(steady_input.sequence_lengths), (std::vector<int32_t>{6, 10}));
    EXPECT_EQ(toInt32Vec(steady_input.prefix_lengths), (std::vector<int32_t>{6, 10}));
    EXPECT_EQ(toInt32Vec(steady_input.input_lengths), (std::vector<int32_t>{1, 1}));
    EXPECT_EQ(toInt32Vec(steady_input.lm_output_indexes), (std::vector<int32_t>{0, 1}));
    EXPECT_EQ(toInt32Vec(steady_input.combo_position_ids), (std::vector<int32_t>{6, 10}));

    // Mixed batch: steady async stream + fresh stream without published device state.
    GptModelInputs mixed_input;
    mixed_input.input_lengths      = torch::tensor({1, 1}, torch::kInt32);
    mixed_input.sequence_lengths   = torch::tensor({99, 4}, torch::kInt32);
    mixed_input.combo_position_ids = torch::tensor({99, 4}, torch::kInt32);
    processor.prepareDecodeDraftModelInput(StreamGroups({s0, s_fresh}), mixed_input, holder);
    EXPECT_EQ(toInt32Vec(mixed_input.combo_tokens), (std::vector<int32_t>{42, 77}));
    EXPECT_EQ(toInt32Vec(mixed_input.sequence_lengths), (std::vector<int32_t>{6, 4}));
    EXPECT_EQ(toInt32Vec(mixed_input.prefix_lengths), (std::vector<int32_t>{6, 4}));
    EXPECT_EQ(toInt32Vec(mixed_input.combo_position_ids), (std::vector<int32_t>{6, 4}));

    // Also verify 1-step device-state path (propose_step == 1) with preferred-device tensors.
    const char* prev_env = std::getenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
    struct EnvRestore {
        std::optional<std::string> prev;
        ~EnvRestore() {
            if (prev.has_value()) {
                setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", prev->c_str(), 1);
            } else {
                unsetenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE");
            }
        }
    } env_restore{prev_env ? std::optional<std::string>(prev_env) : std::nullopt};
    setenv("RTP_LLM_MTP_ASYNC_DEVICE_STATE", "1", 1);

    SpeculativeExecutionConfig one_step_sp_cfg = sp_cfg;
    one_step_sp_cfg.gen_num_per_cycle          = 1;
    MtpBatchStreamProcessor one_step_processor(
        model_config, pd_sep_config, prof_cfg, cache_cfg, one_step_sp_cfg, /*warm_up=*/false);
    GptModelInputs one_step_input;
    one_step_input.input_lengths      = torch::tensor({1}, torch::kInt32);
    one_step_input.sequence_lengths   = torch::tensor({99}, torch::kInt32);
    one_step_input.combo_position_ids = torch::tensor({99}, torch::kInt32);
    one_step_processor.prepareOneStepSpecDecodeModelInput(StreamGroups({s0}), one_step_input, holder);
    EXPECT_EQ(toInt32Vec(one_step_input.combo_tokens), (std::vector<int32_t>{101, 42}));
    EXPECT_EQ(toInt32Vec(one_step_input.prefix_lengths), (std::vector<int32_t>{6}));
    EXPECT_EQ(toInt32Vec(one_step_input.combo_position_ids), (std::vector<int32_t>{6, 7}));
}

TEST_F(MtpExecutorMixedProposalBoundaryTest, StreamAsyncPreferredDevicePathsWorkOnCpuAndCuda) {
    class BoundaryTestableMtpExecutor: public MtpExecutor {
    public:
        using MtpExecutor::MtpExecutor;
        using MtpExecutor::dispatchDecodeAsync;
        using MtpExecutor::gatherPreviousTargetTokens;

        void drainBookkeeping() {
            spec_bookkeeping_runner_.sync(cuda_graph::graphGetCurrentStream());
        }
    };

    auto linear      = test::makeLinearSpec("linear", 16, TYPE_FP16, 1, 1);
    auto full        = test::makeMhaSpec("full", 16, TYPE_FP16, 1, 1);
    auto cache_cfg   = test::makeSingleLayerCacheConfig(linear, CacheGroupType::LINEAR, 16);
    cache_cfg.layer_num = 2;
    cache_cfg.fromGroupedSpecs(
        {linear, full}, {{0}, {1}}, {CacheGroupType::LINEAR, CacheGroupType::FULL}, {"linear", "full"});
    auto draft_cache_cfg = test::makeSingleLayerCacheConfig(full, CacheGroupType::FULL, 16);
    cache_cfg.mtp_sub_configs.push_back(cache_cfg.mergeMTPModule(draft_cache_cfg, 0, cache_cfg.layer_num));
    cache_cfg.finalizeBlockNums(16, RuntimeConfig{});
    const auto linear_group_id = static_cast<int>(cache_cfg.topology().groupIdForTag("linear"));
    cache_cfg.linear_replay    = LinearReplayPlan::create({linear_group_id}, 2, 4, {1, 1}, {1, 1}, false, TYPE_FP16, 1);

    auto cache_manager = std::make_shared<KVCacheManager>(cache_cfg);
    ASSERT_TRUE(cache_manager->init());

    ModelConfig model_config;
    model_config.max_seq_len                               = 128;
    model_config.vocab_size                                = 32;
    model_config.num_layers                                = 2;
    model_config.hidden_size                               = 4;
    model_config.attn_config.tokens_per_block              = 16;
    model_config.hybrid_attention_config.enable_hybrid_attention = true;
    model_config.hybrid_attention_config.hybrid_attention_types = {
        HybridAttentionType::LINEAR, HybridAttentionType::NONE};

    std::optional<BoundaryTestableMtpExecutor> executor_opt;
    {
        py::gil_scoped_acquire gil;
        EngineInitParams       params;
        params.model_config_                        = model_config;
        params.sp_config.type                       = SP_TYPE_MTP;
        params.sp_config.gen_num_per_cycle          = 2;
        params.concurrency_config.concurrency_limit = 4;
        params.py_model                             = py::none();
        params.py_sp_model                          = py::none();
        params.py_eplb                              = py::none();

        auto mtp_model_params                = std::make_unique<std::vector<std::unique_ptr<EngineInitParams>>>();
        auto mtp_params                      = std::make_unique<EngineInitParams>(params);
        mtp_params->model_config_.num_layers = 1;
        mtp_model_params->push_back(std::move(mtp_params));
        auto propose_params =
            std::make_unique<ProposeModelEngineInitParams>(SP_TYPE_MTP, 2, std::move(mtp_model_params));

        executor_opt.emplace(params, propose_params, cache_manager, /*kv_cache_group_num=*/2, /*warm_up=*/true);
    }
    auto& executor = *executor_opt;

    const auto dev_i32 = preferredDeviceOptions(torch::kInt32);
    GenerateConfig cfg;
    cfg.top_k = 1;

    // 1. gatherPreviousTargetTokens must read preferred-device accept_tokens/accept_len
    // without touching host buffers (enforced via incPendingAsyncBookkeeping).
    auto s0      = makeStream({1, 2, 3}, cfg);
    auto s1      = makeStream({4, 5, 6, 7}, cfg);
    auto s_fresh = makeStream({8, 9, 10}, cfg);
    s0->getSPOutputBuffer()->tokens = torch::tensor({999, 888}, torch::kInt32).reshape({1, 2});
    s1->getSPOutputBuffer()->tokens = torch::tensor({998, 887}, torch::kInt32).reshape({1, 2});
    s_fresh->getSPOutputBuffer()->tokens = torch::tensor({77, 10}, torch::kInt32).reshape({1, 2});

    GenerateStream::MtpAsyncDeviceState st0;
    st0.accept_tokens_gpu = torch::tensor({{100, 101, 102}}, dev_i32);
    st0.accept_len_gpu    = torch::tensor({2}, dev_i32);
    s0->setMtpAsyncDeviceState(std::move(st0));

    GenerateStream::MtpAsyncDeviceState st1;
    st1.accept_tokens_gpu = torch::tensor({{200, 201, 202}}, dev_i32);
    st1.accept_len_gpu    = torch::tensor({3}, dev_i32);
    s1->setMtpAsyncDeviceState(std::move(st1));

    s0->incPendingAsyncBookkeeping();
    s1->incPendingAsyncBookkeeping();
    {
        auto pending_guard = std::shared_ptr<void>(nullptr, [s0, s1](void*) {
            s0->decPendingAsyncBookkeepingAndMaybeRelease();
            s1->decPendingAsyncBookkeepingAndMaybeRelease();
        });
        bool from_device_state = false;
        auto prev_all = executor.gatherPreviousTargetTokens(
            StreamGroups({s0, s1}), 2, /*use_device_state=*/true, from_device_state);
        EXPECT_TRUE(from_device_state);
        EXPECT_EQ(toInt32Vec(prev_all), (std::vector<int32_t>{101, 202}));

        from_device_state = false;
        auto prev_mixed = executor.gatherPreviousTargetTokens(
            StreamGroups({s0, s_fresh}), 2, /*use_device_state=*/true, from_device_state);
        EXPECT_TRUE(from_device_state);
        EXPECT_EQ(toInt32Vec(prev_mixed), (std::vector<int32_t>{101, 77}));
    }

    // 2. dispatchDecodeAsync must read preferred-device getNextSeqLenGpu() (10 vs stale host 3)
    // and publish LINEAR cache snapshots when RTP_LLM_DEVICE_INPUT=1.
    const char* prev_dev_in = std::getenv("RTP_LLM_DEVICE_INPUT");
    struct DevInRestore {
        std::optional<std::string> prev;
        ~DevInRestore() {
            if (prev.has_value()) {
                setenv("RTP_LLM_DEVICE_INPUT", prev->c_str(), 1);
            } else {
                unsetenv("RTP_LLM_DEVICE_INPUT");
            }
        }
    } dev_in_restore{prev_dev_in ? std::optional<std::string>(prev_dev_in) : std::nullopt};
    setenv("RTP_LLM_DEVICE_INPUT", "1", 1);

    auto make_hybrid_decode_stream = [&](const std::vector<int32_t>& tokens) {
        auto query             = std::make_shared<GenerateInput>();
        query->input_ids       = torch::tensor(tokens, torch::kInt32);
        query->generate_config = std::make_shared<GenerateConfig>(cfg);
        ResourceContext res;
        res.cache_manager = cache_manager;
        auto stream       = std::make_shared<NormalGenerateStream>(
            query, model_config, RuntimeConfig{}, res, nullptr);
        stream->setIsContextStream(false);
        stream->setScoreLen(3);
        stream->setReserveStep(2);
        auto sp_buf          = std::make_shared<SpeculativeExecutorStreamOutput>();
        sp_buf->propose_step = 2;
        sp_buf->tokens       = torch::tensor({tokens.back(), 10}, torch::kInt32).reshape({1, 2});
        stream->setSPOutputBuffer(sp_buf);
        return stream;
    };

    auto d0 = make_hybrid_decode_stream({1, 2, 3});
    auto d1 = make_hybrid_decode_stream({4, 5, 6, 7});
    ASSERT_TRUE(d0->initKVBlock().ok());
    ASSERT_TRUE(d1->initKVBlock().ok());
    auto kv_guard = std::shared_ptr<void>(nullptr, [d0, d1](void*) {
        d0->releaseResource();
        d1->releaseResource();
    });

    GenerateStream::MtpAsyncDeviceState d0_prev_state;
    d0_prev_state.next_seq_len_gpu         = torch::tensor({10}, dev_i32);
    d0_prev_state.next_seq_len_upper_bound = 10;
    d0->setMtpAsyncDeviceState(std::move(d0_prev_state));

    const auto& lin0  = d0->kvCache().blocks(0, "linear");
    const auto& full0 = d0->kvCache().blocks(0, "full");
    const auto& lin1  = d1->kvCache().blocks(0, "linear");
    const auto& full1 = d1->kvCache().blocks(0, "full");
    ASSERT_GE(lin0.size(), 1u);
    ASSERT_GE(full0.size(), 1u);
    ASSERT_GE(lin1.size(), 1u);
    ASSERT_GE(full1.size(), 1u);
    auto build_table = [&](bool kernel) {
        std::vector<int32_t> vals;
        for (const auto& group : cache_cfg.groups()) {
            const auto& b0 = kernel ? d0->kvCache().kernelBlocks(0, group.tag) : d0->kvCache().blocks(0, group.tag);
            const auto& b1 = kernel ? d1->kvCache().kernelBlocks(0, group.tag) : d1->kvCache().blocks(0, group.tag);
            vals.push_back(b0.at(0));
            vals.push_back(b1.at(0));
        }
        return torch::tensor(vals, dev_i32).reshape({2, 2, 1});
    };
    auto phys_table   = build_table(/*kernel=*/false);
    auto kernel_table = build_table(/*kernel=*/true);

    speculative::SpeculativeSamplerOutput spec_out;
    spec_out.accept_len_cpu    = torch::tensor({2, 1}, torch::kInt32);
    spec_out.accept_tokens_cpu = torch::tensor({{100, 101, 0}, {200, 0, 0}}, torch::kInt32);
    spec_out.accept_len        = spec_out.accept_len_cpu.to(dev_i32.device());
    spec_out.accept_tokens     = spec_out.accept_tokens_cpu.to(dev_i32.device());

    MergedOutput draft_out;
    draft_out.sampler_output.token_ids = torch::tensor({{42}, {55}}, dev_i32);
    draft_out.sampler_output.all_probs =
        torch::zeros({2, 32}, torch::TensorOptions().dtype(torch::kFloat32).device(dev_i32.device()));
    draft_out.model_output.all_hidden_states =
        torch::zeros({6, 4}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev_i32.device()));

    auto status = executor.dispatchDecodeAsync(StreamGroups({d0, d1}),
                                               spec_out,
                                               torch::Tensor(),
                                               phys_table,
                                               kernel_table,
                                               std::move(draft_out),
                                               std::nullopt,
                                               {},
                                               nullptr,
                                               nullptr,
                                               MtpTargetLogprobs{});
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(toInt32Vec(d0->getNextSeqLenGpu()), (std::vector<int32_t>{12}));
    EXPECT_EQ(toInt32Vec(d1->getNextSeqLenGpu()), (std::vector<int32_t>{5}));
    EXPECT_TRUE(d0->hasMtpCacheSnapshot());
    EXPECT_TRUE(d1->hasMtpCacheSnapshot());
    EXPECT_TRUE(tensorOnPreferredDevice(d0->getMtpAsyncDeviceState().next_kv_cache_block_id_gpu));
    EXPECT_TRUE(tensorOnPreferredDevice(d0->getMtpAsyncDeviceState().next_kv_cache_kernel_block_id_gpu));
    executor.drainBookkeeping();
}

}  // namespace
}  // namespace rtp_llm
