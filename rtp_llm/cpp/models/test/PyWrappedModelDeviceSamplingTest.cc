#include "gtest/gtest.h"

#include <pybind11/embed.h>
#include <pybind11/stl.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "rtp_llm/cpp/cache/BufferTypes.h"
#include "rtp_llm/cpp/cache/CacheConfig.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/cache/test/CacheConfigTestUtils.h"
#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"

namespace py = pybind11;

namespace rtp_llm {
namespace {

std::vector<int32_t> toInt32Vec(const torch::Tensor& tensor) {
    auto cpu = tensor.cpu().to(torch::kInt32).contiguous();
    return std::vector<int32_t>(cpu.data_ptr<int32_t>(), cpu.data_ptr<int32_t>() + cpu.numel());
}

class PyWrappedModelDeviceSamplingTest: public ::testing::Test {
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
        auto op_defs_mod = py::module_::create_extension_module("_op_defs_dev_sampling_test", nullptr, &op_defs_mod_def);
        torch_ext::registerPyOpDefs(op_defs_mod);
        py::module_::import("sys").attr("modules")["_op_defs_dev_sampling_test"] = op_defs_mod;
        gil_release_ = std::make_unique<py::gil_scoped_release>();
    }

    static void TearDownTestSuite() {
        gil_release_.reset();
        interpreter_.reset();
    }

    std::unique_ptr<PyWrappedModel> makeModel(bool with_device_sampling, bool with_mtp_fused) {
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

        py::gil_scoped_acquire gil;
        py::dict               ns;
        ns["with_device_sampling"] = with_device_sampling;
        ns["with_mtp_fused"]       = with_mtp_fused;
        py::exec(R"(
import torch
import _op_defs_dev_sampling_test as op_defs

class _RecoverableForwardError(RuntimeError):
    pass

class _DeviceSamplingStubModel:
    recoverable_forward_error_type = _RecoverableForwardError

    def __init__(self, dev_sampling, mtp_fused):
        self.supports_device_lm_head = bool(dev_sampling)
        self.supports_device_sampling = bool(dev_sampling)
        self.forward_calls = []
        self.commit_calls = []
        self.propose_calls = []
        self.next_mode = "sampled"
        self.raise_recoverable = False
        if not mtp_fused:
            self.mtp_commit_and_propose_batch = None
            self.mtp_propose_batch = None

    def initialize(self, init_resources):
        return True

    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        return None

    def forward(self, inputs, fmha_impl):
        self.forward_calls.append({
            "compute_lm_head": bool(inputs.compute_lm_head),
            "return_sampled_tokens": bool(inputs.return_sampled_tokens),
            "total_tokens": int(inputs.attention_inputs.total_tokens),
        })
        if self.next_mode == "sampled":
            hidden = torch.empty((0, 0), dtype=torch.bfloat16)
            out = op_defs.PyModelOutputs(hidden)
            out.sampled_tokens = torch.tensor([7, 9], dtype=torch.int32)
            out.sampled_probs = torch.tensor([0.8, 0.9], dtype=torch.float32)
            return out
        elif self.next_mode == "logits":
            hidden = torch.empty((0, 0), dtype=torch.bfloat16)
            out = op_defs.PyModelOutputs(hidden)
            out.logits = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.2, 0.0]], dtype=torch.float32)
            return out
        elif self.next_mode == "all_logits":
            hidden = torch.empty((0, 0), dtype=torch.bfloat16)
            out = op_defs.PyModelOutputs(hidden)
            total = int(inputs.attention_inputs.total_tokens) or int(inputs.input_ids.numel())
            out.logits = torch.arange(total * 3, dtype=torch.float32).view(total, 3)
            return out
        else:
            total = int(inputs.attention_inputs.total_tokens) or int(inputs.input_ids.numel())
            return op_defs.PyModelOutputs(torch.ones((total, 4), dtype=torch.bfloat16))

    def mtp_commit_and_propose_batch(self, accept_tokens, accept_len, target_hiddens, kv_block_ids, seq_lens, propose_steps):
        if self.raise_recoverable:
            raise _RecoverableForwardError("tpu commit transient failure")
        self.commit_calls.append({
            "accept_tokens": accept_tokens.tolist(),
            "accept_len": accept_len.tolist(),
            "target_hiddens_is_none": target_hiddens is None,
            "kv_block_ids": kv_block_ids.tolist(),
            "seq_lens": seq_lens.tolist(),
            "propose_steps": int(propose_steps),
        })
        batch_size = int(accept_tokens.shape[0])
        if self.next_mode == "kv_fallback":
            return (torch.full((batch_size, 1), 13, dtype=torch.int32), True)
        return (torch.arange(1, batch_size * int(propose_steps) + 1, dtype=torch.int32).view(batch_size, int(propose_steps)), False)

    def mtp_propose_batch(self, seed_tokens, seed_hiddens, kv_block_ids, seq_lens, propose_steps):
        self.propose_calls.append({
            "seed_tokens": seed_tokens.tolist(),
            "seed_hiddens_is_none": seed_hiddens is None,
            "kv_block_ids": kv_block_ids.tolist(),
            "seq_lens": seq_lens.tolist(),
            "propose_steps": int(propose_steps),
        })
        batch_size = int(seed_tokens.shape[0])
        return torch.full((batch_size, int(propose_steps)), 42, dtype=torch.int32)
)",
                 ns);
        py::object py_model = ns["_DeviceSamplingStubModel"](with_device_sampling, with_mtp_fused);
        return std::make_unique<PyWrappedModel>(params,
                                                std::move(py_model),
                                                /*is_prefill_cuda_graph_mode=*/false,
                                                /*use_spec_decoding=*/false,
                                                DSparkModelRole::NONE,
                                                /*allow_cuda_graph=*/false,
                                                /*track_cache_store_completion=*/false,
                                                /*enable_cache_store=*/false);
    }

    GptModelInputs makePrefillInputs() {
        GptModelInputs inputs;
        inputs.combo_tokens      = torch::tensor({10, 11, 12, 13}, torch::kInt32);
        inputs.input_lengths     = torch::tensor({2, 2}, torch::kInt32);
        inputs.sequence_lengths  = torch::empty({0}, torch::kInt32);
        inputs.prefix_lengths    = torch::tensor({0, 0}, torch::kInt32);
        inputs.lm_output_indexes = torch::tensor({1, 3}, torch::kInt32);
        return inputs;
    }

    static std::unique_ptr<py::scoped_interpreter> interpreter_;
    static std::unique_ptr<py::gil_scoped_release> gil_release_;
};

std::unique_ptr<py::scoped_interpreter> PyWrappedModelDeviceSamplingTest::interpreter_;
std::unique_ptr<py::gil_scoped_release> PyWrappedModelDeviceSamplingTest::gil_release_;

TEST_F(PyWrappedModelDeviceSamplingTest, CapabilityDiscoveryDefaultsAndExplicitFlags) {
    auto disabled = makeModel(/*with_device_sampling=*/false, /*with_mtp_fused=*/false);
    EXPECT_FALSE(disabled->supportsDeviceLmHead());
    EXPECT_FALSE(disabled->supportsDeviceSampling());
    EXPECT_FALSE(disabled->supportsFusedMtpCommitAndPropose());
    EXPECT_FALSE(disabled->supportsFusedMtpPropose());

    auto enabled = makeModel(/*with_device_sampling=*/true, /*with_mtp_fused=*/true);
    EXPECT_TRUE(enabled->supportsDeviceLmHead());
    EXPECT_TRUE(enabled->supportsDeviceSampling());
    EXPECT_TRUE(enabled->supportsFusedMtpCommitAndPropose());
    EXPECT_TRUE(enabled->supportsFusedMtpPropose());
}

TEST_F(PyWrappedModelDeviceSamplingTest, SamplingHintBranchesAndHiddenSkipContract) {
    auto model  = makeModel(/*with_device_sampling=*/true, /*with_mtp_fused=*/false);
    auto inputs = makePrefillInputs();

    // Branch 1: sampled_tokens returned alongside empty (0, 0) hidden_states -> no hidden size check crash.
    model->setNextForwardSamplingHint(/*compute_lm_head=*/true, /*return_sampled_tokens=*/true);
    auto out1 = model->forward(inputs);
    EXPECT_FALSE(out1.logits.defined());
    auto sampled = model->consumeDeviceSamplingResult();
    ASSERT_TRUE(sampled.sampled_tokens.defined());
    EXPECT_EQ(toInt32Vec(sampled.sampled_tokens), (std::vector<int32_t>{7, 9}));
    ASSERT_TRUE(sampled.sampled_probs.defined());
    // Second consume is cleared.
    auto empty_res = model->consumeDeviceSamplingResult();
    EXPECT_FALSE(empty_res.sampled_tokens.defined());

    // Hint must be one-shot: calling forward without hint resets flags to false.
    {
        py::gil_scoped_acquire gil;
        model->getPyModel().attr("next_mode") = "hidden";
    }
    auto out_reset = model->forward(inputs);
    EXPECT_TRUE(out_reset.all_hidden_states.defined());

    // Branch 2: logits returned directly from device lm_head.
    {
        py::gil_scoped_acquire gil;
        model->getPyModel().attr("next_mode") = "logits";
    }
    model->setNextForwardSamplingHint(/*compute_lm_head=*/true, /*return_sampled_tokens=*/false);
    auto out2 = model->forward(inputs);
    ASSERT_TRUE(out2.logits.defined());
    EXPECT_EQ(out2.logits.size(0), 2);
    EXPECT_EQ(out2.logits.size(1), 3);

    // Guard: need_all_logits suppresses return_sampled_tokens even if hint requested it.
    {
        py::gil_scoped_acquire gil;
        model->getPyModel().attr("next_mode") = "all_logits";
    }
    inputs.need_all_logits = true;
    model->setNextForwardSamplingHint(/*compute_lm_head=*/true, /*return_sampled_tokens=*/true);
    auto out3 = model->forward(inputs);
    ASSERT_TRUE(out3.all_logits.defined());
    EXPECT_EQ(out3.all_logits.size(0), 4);
    EXPECT_EQ(out3.logits.size(0), 2);

    // Guard: skip_lm_head suppresses compute_lm_head and return_sampled_tokens even with sampling hint.
    inputs.need_all_logits = false;
    inputs.skip_lm_head    = true;
    {
        py::gil_scoped_acquire gil;
        model->getPyModel().attr("next_mode") = "hidden";
    }
    model->setNextForwardSamplingHint(/*compute_lm_head=*/true, /*return_sampled_tokens=*/true);
    auto out4 = model->forward(inputs);
    EXPECT_TRUE(out4.all_hidden_states.defined());

    py::gil_scoped_acquire gil;
    auto                   calls = model->getPyModel().attr("forward_calls").cast<std::vector<py::dict>>();
    ASSERT_EQ(calls.size(), 5u);
    EXPECT_TRUE(calls[0]["compute_lm_head"].cast<bool>());
    EXPECT_TRUE(calls[0]["return_sampled_tokens"].cast<bool>());
    EXPECT_FALSE(calls[1]["compute_lm_head"].cast<bool>());
    EXPECT_FALSE(calls[1]["return_sampled_tokens"].cast<bool>());
    EXPECT_TRUE(calls[2]["compute_lm_head"].cast<bool>());
    EXPECT_FALSE(calls[2]["return_sampled_tokens"].cast<bool>());
    EXPECT_TRUE(calls[3]["compute_lm_head"].cast<bool>());
    EXPECT_FALSE(calls[3]["return_sampled_tokens"].cast<bool>());
    EXPECT_FALSE(calls[4]["compute_lm_head"].cast<bool>());
    EXPECT_FALSE(calls[4]["return_sampled_tokens"].cast<bool>());
}

TEST_F(PyWrappedModelDeviceSamplingTest, FusedMtpBridgeSelectsKvGroupAndHandlesFallback) {
    auto model = makeModel(/*with_device_sampling=*/true, /*with_mtp_fused=*/true);

    // Draft model owns the "mtp_full" cache group while 3D kv_block_ids from a multi-group target puts "mtp_full" at row 1.
    auto        full = test::makeMhaSpec("mtp_full", 16, TYPE_BF16, 1, 1);
    CacheConfig cache_cfg;
    cache_cfg.layer_num = 1;
    cache_cfg.fromGroupedSpecs({full}, {{0}}, {CacheGroupType::FULL}, {"mtp_full"});
    model->kv_cache_layer_layout_ = GroupedCacheLayerLayout(
        cache_cfg.topologyPtr(),
        GroupedCacheLayerLayout::GroupLayouts{{"mtp_full", CacheLayerLayout(std::vector<BlockBufferPtrInfo>(1))}});

    auto kv_3d = torch::tensor({{{10, 11}, {12, 13}}, {{20, 21}, {22, 23}}}, torch::kInt32);
    auto sel2d = model->selectDraftKvBlockIds(kv_3d, {"linear", "mtp_full"});
    ASSERT_EQ(sel2d.dim(), 2);
    EXPECT_EQ(toInt32Vec(sel2d), (std::vector<int32_t>{20, 21, 22, 23}));

    auto empty_hiddens = torch::empty({0, 0}, torch::kBFloat16);
    auto accept_tokens = torch::tensor({{100, 101}, {200, 201}}, torch::kInt32);
    auto accept_len    = torch::tensor({2, 1}, torch::kInt32);
    auto seq_lens      = torch::tensor({5, 6}, torch::kInt32);
    auto commit_res =
        model->mtpCommitAndPropose(accept_tokens, accept_len, empty_hiddens, kv_3d, {"linear", "mtp_full"}, seq_lens, 3);
    EXPECT_FALSE(commit_res.kv_fallback_needed);
    ASSERT_TRUE(commit_res.draft_tokens.defined());
    EXPECT_EQ(commit_res.draft_tokens.sizes(), (std::vector<int64_t>{2, 3}));
    EXPECT_EQ(toInt32Vec(commit_res.draft_tokens), (std::vector<int32_t>{1, 2, 3, 4, 5, 6}));

    {
        py::gil_scoped_acquire gil;
        auto                   calls = model->getPyModel().attr("commit_calls").cast<std::vector<py::dict>>();
        ASSERT_EQ(calls.size(), 1u);
        EXPECT_TRUE(calls[0]["target_hiddens_is_none"].cast<bool>());
        model->getPyModel().attr("next_mode") = "kv_fallback";
    }
    auto fb_res = model->mtpCommitAndPropose(
        accept_tokens, accept_len, torch::Tensor(), kv_3d, {"linear", "mtp_full"}, seq_lens, 3);
    EXPECT_TRUE(fb_res.kv_fallback_needed);
    EXPECT_EQ(toInt32Vec(fb_res.draft_tokens), (std::vector<int32_t>{13, 13}));

    auto seeds       = torch::tensor({13, 13}, torch::kInt32);
    auto propose_res = model->mtpPropose(seeds, empty_hiddens, kv_3d, {"linear", "mtp_full"}, seq_lens, 2);
    EXPECT_EQ(propose_res.sizes(), (std::vector<int64_t>{2, 2}));
    EXPECT_EQ(toInt32Vec(propose_res), (std::vector<int32_t>{42, 42, 42, 42}));

    {
        py::gil_scoped_acquire gil;
        model->getPyModel().attr("raise_recoverable") = true;
    }
    EXPECT_THROW((void)model->mtpCommitAndPropose(
                     accept_tokens, accept_len, torch::Tensor(), kv_3d, {"linear", "mtp_full"}, seq_lens, 3),
                 ModelRequestError);
}

}  // namespace
}  // namespace rtp_llm
