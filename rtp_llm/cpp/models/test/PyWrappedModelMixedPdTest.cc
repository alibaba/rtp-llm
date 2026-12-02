#include "gtest/gtest.h"

#include <pybind11/embed.h>
#include <optional>
#include <stdexcept>
#include <vector>

#include "rtp_llm/cpp/models/PyWrappedModel.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"

namespace py = pybind11;

namespace rtp_llm {
namespace {

std::vector<int32_t> toInt32Vec(const torch::Tensor& tensor) {
    auto cpu = tensor.cpu().to(torch::kInt32).contiguous();
    return std::vector<int32_t>(cpu.data_ptr<int32_t>(), cpu.data_ptr<int32_t>() + cpu.numel());
}

class PyWrappedModelMixedPdTest: public ::testing::Test {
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
        auto op_defs_mod = py::module_::create_extension_module("_op_defs_test", nullptr, &op_defs_mod_def);
        torch_ext::registerPyOpDefs(op_defs_mod);
        py::module_::import("sys").attr("modules")["_op_defs_test"] = op_defs_mod;
        gil_release_ = std::make_unique<py::gil_scoped_release>();
    }

    static void TearDownTestSuite() {
        gil_release_.reset();
        interpreter_.reset();
    }

    std::unique_ptr<PyWrappedModel> makeModel(std::optional<bool> supports_mixed) {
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
        py::exec(R"(
import torch
import _op_defs_test

class _StubModel:
    def initialize(self, init_resources):
        return True
    def prepare_fmha_impl(self, inputs, is_cuda_graph=False):
        return None
    def forward(self, inputs, fmha_impl):
        attn = inputs.attention_inputs
        total = int(attn.total_tokens)
        self.last_seen = {
            "is_prefill": bool(attn.is_prefill),
            "total_tokens": total,
            "input_lengths": attn.input_lengths.tolist(),
            "cu_seqlens": attn.cu_seqlens.tolist(),
            "padding_offset": attn.padding_offset.tolist(),
        }
        return _op_defs_test.PyModelOutputs(torch.arange(total * 4, dtype=torch.bfloat16).view(total, 4))
)",
                 ns);
        py::object py_model = ns["_StubModel"]();
        if (supports_mixed.has_value()) {
            py_model.attr("supports_mixed_prefill_decode") = *supports_mixed;
        }
        return std::make_unique<PyWrappedModel>(params,
                                                std::move(py_model),
                                                /*is_prefill_cuda_graph_mode=*/false,
                                                /*use_spec_decoding=*/false,
                                                DSparkModelRole::NONE,
                                                /*allow_cuda_graph=*/false,
                                                /*track_cache_store_completion=*/false,
                                                /*enable_cache_store=*/false);
    }

    static GptModelInputs makeMixedInputs() {
        GptModelInputs inputs;
        // 2 decode rows (original prompt lengths [50, 99] != 1, sequence_lengths [10, 20])
        // followed by 2 context rows (q_lens [3, 5], prefix_lengths [4, 2]).
        inputs.combo_tokens      = torch::arange(0, 10, torch::kInt32);
        inputs.input_lengths     = torch::tensor({50, 99, 3, 5}, torch::kInt32);
        inputs.sequence_lengths  = torch::tensor({10, 20}, torch::kInt32);
        inputs.prefix_lengths    = torch::tensor({4, 2}, torch::kInt32);
        inputs.lm_output_indexes = torch::tensor({0, 1, 4, 9}, torch::kInt32);
        return inputs;
    }

    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
    inline static std::unique_ptr<py::gil_scoped_release> gil_release_;
};

TEST_F(PyWrappedModelMixedPdTest, RejectsMixedBatchWhenUnsupported) {
    auto model_unset = makeModel(std::nullopt);
    EXPECT_FALSE(model_unset->supports_mixed_prefill_decode_);
    auto inputs = makeMixedInputs();
    EXPECT_THROW(
        {
            try {
                (void)model_unset->buildPyAttentionInputs(inputs);
            } catch (const std::exception& e) {
                EXPECT_NE(std::string(e.what()).find("mixed prefill+decode batch"), std::string::npos);
                throw;
            }
        },
        std::exception);

    auto model_false = makeModel(false);
    EXPECT_FALSE(model_false->supports_mixed_prefill_decode_);
    EXPECT_THROW((void)model_false->buildPyAttentionInputs(inputs), std::exception);
}

TEST_F(PyWrappedModelMixedPdTest, BuildsMixedMetadataAndPaddingOffsetWhenSupported) {
    auto model = makeModel(true);
    EXPECT_TRUE(model->supports_mixed_prefill_decode_);

    auto inputs = makeMixedInputs();
    model->prepareAttentionInputs(inputs);
    const auto& attn = model->attention_inputs_;

    EXPECT_FALSE(attn.is_prefill);
    EXPECT_EQ(attn.total_tokens, 10);
    EXPECT_EQ(attn.context_total_kv_length, 46);
    // inputs.input_lengths is preserved for downstream decode prompt-length inspection.
    EXPECT_EQ(toInt32Vec(attn.input_lengths), (std::vector<int32_t>{50, 99, 3, 5}));
    EXPECT_EQ(toInt32Vec(attn.cu_seqlens), (std::vector<int32_t>{0, 1, 2, 5, 10}));
    EXPECT_EQ(toInt32Vec(attn.cu_seqlens_device), (std::vector<int32_t>{0, 1, 2, 5, 10}));
    EXPECT_EQ(toInt32Vec(attn.cu_kv_seqlens_device), (std::vector<int32_t>{0, 11, 32, 39, 46}));
    EXPECT_EQ(toInt32Vec(attn.decode_cu_seqlens), (std::vector<int32_t>{0, 1, 2}));
    EXPECT_EQ(toInt32Vec(attn.decode_cu_seqlens_device), (std::vector<int32_t>{0, 1, 2}));
    // Padding offset must be computed with q_lengths=[1, 1, 3, 5] (max=5), NOT [50, 99, 3, 5].
    ASSERT_EQ(attn.padding_offset.numel(), 10);
    EXPECT_EQ(toInt32Vec(attn.padding_offset), (std::vector<int32_t>{0, 4, 8, 8, 8, 10, 10, 10, 10, 10}));
}

TEST_F(PyWrappedModelMixedPdTest, PreservesPurePrefillAndPureDecodePaths) {
    auto model = makeModel(true);
    EXPECT_TRUE(model->supports_mixed_prefill_decode_);

    GptModelInputs prefill;
    prefill.combo_tokens      = torch::arange(0, 7, torch::kInt32);
    prefill.input_lengths     = torch::tensor({3, 4}, torch::kInt32);
    prefill.sequence_lengths  = torch::empty({0}, torch::kInt32);
    prefill.prefix_lengths    = torch::tensor({2, 0}, torch::kInt32);
    prefill.lm_output_indexes = torch::tensor({2, 6}, torch::kInt32);
    model->prepareAttentionInputs(prefill);
    EXPECT_TRUE(model->attention_inputs_.is_prefill);
    EXPECT_EQ(model->attention_inputs_.total_tokens, 7);
    EXPECT_EQ(model->attention_inputs_.context_total_kv_length, 9);
    EXPECT_EQ(toInt32Vec(model->attention_inputs_.cu_seqlens), (std::vector<int32_t>{0, 3, 7}));

    GptModelInputs decode;
    decode.combo_tokens      = torch::tensor({11, 22}, torch::kInt32);
    decode.input_lengths     = torch::tensor({5, 9}, torch::kInt32);
    decode.sequence_lengths  = torch::tensor({7, 8}, torch::kInt32);
    decode.prefix_lengths    = torch::empty({0}, torch::kInt32);
    decode.lm_output_indexes = torch::tensor({0, 1}, torch::kInt32);
    model->prepareAttentionInputs(decode);
    EXPECT_FALSE(model->attention_inputs_.is_prefill);
    EXPECT_EQ(model->attention_inputs_.total_tokens, 0);
    EXPECT_EQ(toInt32Vec(model->attention_inputs_.decode_cu_seqlens), (std::vector<int32_t>{0, 1, 2}));
}

TEST_F(PyWrappedModelMixedPdTest, EndToEndForwardMixedPassesValidatedAttentionInputs) {
    auto model  = makeModel(true);
    auto inputs = makeMixedInputs();
    auto out    = model->forward(inputs);
    ASSERT_TRUE(out.all_hidden_states.defined());
    EXPECT_EQ(out.all_hidden_states.size(0), 10);
    EXPECT_EQ(out.all_hidden_states.size(1), 4);

    py::gil_scoped_acquire gil;
    auto                   seen = model->getPyModel().attr("last_seen");
    EXPECT_FALSE(seen["is_prefill"].cast<bool>());
    EXPECT_EQ(seen["total_tokens"].cast<int>(), 10);
    EXPECT_EQ(seen["input_lengths"].cast<std::vector<int>>(), (std::vector<int>{50, 99, 3, 5}));
    EXPECT_EQ(seen["cu_seqlens"].cast<std::vector<int>>(), (std::vector<int>{0, 1, 2, 5, 10}));
    EXPECT_EQ(seen["padding_offset"].cast<std::vector<int>>(), (std::vector<int>{0, 4, 8, 8, 8, 10, 10, 10, 10, 10}));
}

TEST_F(PyWrappedModelMixedPdTest, ParsesMixedPDFusionSchedulerMode) {
    EXPECT_EQ(parsePDFusionSchedulerMode(""), PDFusionSchedulerMode::DEFAULT);
    EXPECT_EQ(parsePDFusionSchedulerMode("ratio"), PDFusionSchedulerMode::RATIO);
    EXPECT_EQ(parsePDFusionSchedulerMode("mixed"), PDFusionSchedulerMode::MIXED);
    EXPECT_EQ(parsePDFusionSchedulerMode("unknown"), PDFusionSchedulerMode::UNKNOWN);
}

TEST_F(PyWrappedModelMixedPdTest, RejectsNonBoolSupportsMixedPrefillDecodeAttribute) {
    py::gil_scoped_acquire gil;
    py::dict               ns;
    py::exec(R"(
class _MethodModel:
    def supports_mixed_prefill_decode(self):
        return False

class _IntModel:
    supports_mixed_prefill_decode = 1
)",
             ns);
    EXPECT_THROW((void)resolveModelSupportsMixedPrefillDecode(ns["_MethodModel"]()), std::exception);
    EXPECT_THROW((void)resolveModelSupportsMixedPrefillDecode(ns["_IntModel"]()), std::exception);
}

}  // namespace
}  // namespace rtp_llm
