#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/embed.h>
#include "gtest/gtest.h"
#include "rtp_llm/cpp/models/SpeculativeHooks.h"

namespace py = pybind11;

namespace rtp_llm {
namespace {

class PySpeculativeCapabilitiesTest: public ::testing::Test {
public:
    static void SetUpTestSuite() {
        if (!Py_IsInitialized()) {
            interpreter_ = std::make_unique<py::scoped_interpreter>();
        }
    }

    static void TearDownTestSuite() {
        interpreter_.reset();
    }

private:
    inline static std::unique_ptr<py::scoped_interpreter> interpreter_;
};

TEST_F(PySpeculativeCapabilitiesTest, NoneModelReturnsSafeReconciledDefaults) {
    const auto caps = readPySpeculativeCapabilities(py::none());
    EXPECT_EQ(caps.propose_method, "forward");
    EXPECT_FALSE(caps.commit_method.has_value());
    EXPECT_FALSE(caps.owns_draft_sampling);
    EXPECT_TRUE(caps.skip_post_layers_on_commit);
    EXPECT_TRUE(caps.needs_target_verify_seq_len_plus_1);
    EXPECT_FALSE(caps.needs_context_total_kv_length.has_value());
    EXPECT_FALSE(caps.eager_outputs_owned);
    EXPECT_EQ(caps.cuda_graph_input_hidden_size, 0);
    EXPECT_FALSE(caps.cuda_graph_position_id_len_factor.has_value());
    EXPECT_FALSE(caps.cuda_graph_draft_prefill_uses_request_lanes);
    EXPECT_FALSE(caps.cuda_graph_propose_tokens_per_bs.has_value());
    EXPECT_FALSE(caps.cuda_graph_commit_tokens_per_bs.has_value());
    EXPECT_FALSE(caps.supports_mtp_indexer_share);
    EXPECT_EQ(caps.mtp_indexer_topk, 0);
    EXPECT_FALSE(caps.requires_prefill_role_for_speculative_cp);
    EXPECT_FALSE(caps.supports_shared_target_kv);
    EXPECT_TRUE(caps.shared_target_kv_layers.empty());
    EXPECT_FALSE(caps.supports_cuda_graph_clone);
    EXPECT_FALSE(caps.supports_mega_moe_buffer_share);
    EXPECT_FALSE(caps.keep_full_model_config_in_init.has_value());
    EXPECT_FALSE(caps.single_module_only_in_init.has_value());

    EXPECT_TRUE(resolveNeedsContextTotalKvLength(PyModelRole::STANDARD, caps));
    EXPECT_FALSE(resolveNeedsContextTotalKvLength(PyModelRole::DRAFT_PROPOSE, caps));
    EXPECT_FALSE(resolveNeedsContextTotalKvLength(PyModelRole::DRAFT_COMMIT, caps));
    EXPECT_FALSE(resolveEagerOutputsOwned(PyModelRole::STANDARD, caps));
    EXPECT_TRUE(resolveSkipPostLayersOnCommit(PyModelRole::DRAFT_COMMIT, caps));
    EXPECT_FALSE(resolveSkipPostLayersOnCommit(PyModelRole::DRAFT_PROPOSE, caps));
}

TEST_F(PySpeculativeCapabilitiesTest, ParsesBothDictAndDataclassAndResolvesRoleHelpers) {
    py::dict scope = py::globals().attr("copy")();
    py::exec(R"(
from dataclasses import dataclass, field

@dataclass
class FakeCaps:
    propose_method: str = "forward_propose"
    commit_method: str = "forward_commit"
    owns_draft_sampling: bool = True
    skip_post_layers_on_commit: bool = False
    needs_target_verify_seq_len_plus_1: bool = False
    needs_context_total_kv_length: bool = True
    eager_outputs_owned: bool = True
    cuda_graph_input_hidden_size: int = 128
    cuda_graph_position_id_len_factor: int = 4
    cuda_graph_draft_prefill_uses_request_lanes: bool = True
    cuda_graph_propose_tokens_per_bs: int = 7
    cuda_graph_commit_tokens_per_bs: int = 9
    supports_mtp_indexer_share: bool = True
    mtp_indexer_topk: int = 64
    requires_prefill_role_for_speculative_cp: bool = True
    supports_shared_target_kv: bool = True
    shared_target_kv_layers: dict = field(default_factory=lambda: {"shared_kv": [0, 2]})
    supports_cuda_graph_clone: bool = True
    supports_mega_moe_buffer_share: bool = True
    keep_full_model_config_in_init: bool = True
    single_module_only_in_init: bool = False

class DataclassModel:
    def get_speculative_capabilities(self):
        return FakeCaps()

class DictModel:
    def get_speculative_capabilities(self):
        return {
            "propose_method": "forward_propose",
            "commit_method": None,
            "skip_post_layers_on_commit": True,
            "needs_context_total_kv_length": False,
            "cuda_graph_position_id_len_factor": None,
            "shared_target_kv_layers": {"aux_kv": [1, 3]},
        }

dc_model = DataclassModel()
dict_model = DictModel()
)",
             scope);

    const auto dc_caps = readPySpeculativeCapabilities(scope["dc_model"]);
    EXPECT_EQ(dc_caps.propose_method, "forward_propose");
    ASSERT_TRUE(dc_caps.commit_method.has_value());
    EXPECT_EQ(*dc_caps.commit_method, "forward_commit");
    EXPECT_TRUE(dc_caps.owns_draft_sampling);
    EXPECT_FALSE(dc_caps.skip_post_layers_on_commit);
    EXPECT_FALSE(dc_caps.needs_target_verify_seq_len_plus_1);
    ASSERT_TRUE(dc_caps.needs_context_total_kv_length.has_value());
    EXPECT_TRUE(*dc_caps.needs_context_total_kv_length);
    EXPECT_TRUE(dc_caps.eager_outputs_owned);
    EXPECT_EQ(dc_caps.cuda_graph_input_hidden_size, 128);
    ASSERT_TRUE(dc_caps.cuda_graph_position_id_len_factor.has_value());
    EXPECT_EQ(*dc_caps.cuda_graph_position_id_len_factor, 4);
    EXPECT_TRUE(dc_caps.cuda_graph_draft_prefill_uses_request_lanes);
    ASSERT_TRUE(dc_caps.cuda_graph_propose_tokens_per_bs.has_value());
    EXPECT_EQ(*dc_caps.cuda_graph_propose_tokens_per_bs, 7);
    ASSERT_TRUE(dc_caps.cuda_graph_commit_tokens_per_bs.has_value());
    EXPECT_EQ(*dc_caps.cuda_graph_commit_tokens_per_bs, 9);
    EXPECT_TRUE(dc_caps.supports_mtp_indexer_share);
    EXPECT_EQ(dc_caps.mtp_indexer_topk, 64);
    EXPECT_TRUE(dc_caps.requires_prefill_role_for_speculative_cp);
    EXPECT_TRUE(dc_caps.supports_shared_target_kv);
    EXPECT_EQ(dc_caps.shared_target_kv_layers.at("shared_kv"), (std::vector<int64_t>{0, 2}));
    EXPECT_TRUE(dc_caps.supports_cuda_graph_clone);
    EXPECT_TRUE(dc_caps.supports_mega_moe_buffer_share);
    ASSERT_TRUE(dc_caps.keep_full_model_config_in_init.has_value());
    EXPECT_TRUE(*dc_caps.keep_full_model_config_in_init);
    ASSERT_TRUE(dc_caps.single_module_only_in_init.has_value());
    EXPECT_FALSE(*dc_caps.single_module_only_in_init);

    EXPECT_EQ(resolvePyModelForwardMethod(PyModelRole::STANDARD, dc_caps), "forward");
    EXPECT_EQ(resolvePyModelForwardMethod(PyModelRole::DRAFT_PROPOSE, dc_caps), "forward_propose");
    EXPECT_EQ(resolvePyModelForwardMethod(PyModelRole::DRAFT_COMMIT, dc_caps), "forward_commit");
    EXPECT_TRUE(resolveNeedsContextTotalKvLength(PyModelRole::DRAFT_PROPOSE, dc_caps));
    EXPECT_TRUE(resolveEagerOutputsOwned(PyModelRole::DRAFT_COMMIT, dc_caps));
    EXPECT_TRUE(resolveEagerOutputsOwned(PyModelRole::STANDARD, dc_caps));
    EXPECT_FALSE(resolveSkipPostLayersOnCommit(PyModelRole::DRAFT_COMMIT, dc_caps));

    SpeculativeExecutionConfig sp_cfg;
    sp_cfg.type              = SP_TYPE_DSPARK;
    sp_cfg.gen_num_per_cycle = 3;
    EXPECT_EQ(resolveGraphNumTokensPerBs(PyModelRole::DRAFT_PROPOSE, dc_caps, false, sp_cfg, 128, 1), 7);
    EXPECT_EQ(resolveGraphNumTokensPerBs(PyModelRole::DRAFT_COMMIT, dc_caps, false, sp_cfg, 128, 1), 9);

    const auto dict_caps = readPySpeculativeCapabilities(scope["dict_model"]);
    EXPECT_EQ(dict_caps.propose_method, "forward_propose");
    EXPECT_FALSE(dict_caps.commit_method.has_value());
    EXPECT_TRUE(dict_caps.skip_post_layers_on_commit);
    ASSERT_TRUE(dict_caps.needs_context_total_kv_length.has_value());
    EXPECT_FALSE(*dict_caps.needs_context_total_kv_length);
    EXPECT_FALSE(dict_caps.cuda_graph_position_id_len_factor.has_value());
    EXPECT_EQ(dict_caps.shared_target_kv_layers.at("aux_kv"), (std::vector<int64_t>{1, 3}));
    EXPECT_FALSE(resolveNeedsContextTotalKvLength(PyModelRole::STANDARD, dict_caps));
}

TEST_F(PySpeculativeCapabilitiesTest, LegacyHasattrFallbackWithoutCapabilitiesMethod) {
    py::dict scope = py::globals().attr("copy")();
    py::exec(R"(
class LegacyModel:
    def cuda_graph_input_hidden_size(self):
        return 64
    def cuda_graph_position_id_len_factor(self):
        return 3
    def shared_target_kv_layers(self):
        return {"shared_kv": [0]}
    def clone_for_cuda_graph(self):
        return self
    def forward_propose(self, x):
        return x
    def forward_commit(self, x):
        return x
    def prepare_draft_prefill_inputs(self, draft_input, ctx):
        pass

class LegacyEnumPolicy:
    def get_draft_input_policy(self):
        from enum import Enum
        class Mode(Enum):
            PYTHON_HOOK = "python_hook"
        return {
            "shift_prefill_tokens": False,
            "shift_prefill_positions": False,
            "multimodal_shift_mode": Mode.PYTHON_HOOK,
            "has_prepare_draft_prefill_hook": True,
        }
    def prepare_draft_prefill_inputs(self, draft_input, ctx):
        pass

class InvalidPolicyModel:
    def get_draft_input_policy(self):
        return {"has_prepare_draft_prefill_hook": True}

legacy = LegacyModel()
enum_policy = LegacyEnumPolicy()
invalid_policy = InvalidPolicyModel()
)",
             scope);

    const auto caps = readPySpeculativeCapabilities(scope["legacy"]);
    EXPECT_EQ(caps.propose_method, "forward_propose");
    ASSERT_TRUE(caps.commit_method.has_value());
    EXPECT_EQ(*caps.commit_method, "forward_commit");
    EXPECT_EQ(caps.cuda_graph_input_hidden_size, 64);
    ASSERT_TRUE(caps.cuda_graph_position_id_len_factor.has_value());
    EXPECT_EQ(*caps.cuda_graph_position_id_len_factor, 3);
    EXPECT_TRUE(caps.supports_shared_target_kv);
    EXPECT_EQ(caps.shared_target_kv_layers.at("shared_kv"), (std::vector<int64_t>{0}));
    EXPECT_TRUE(caps.supports_cuda_graph_clone);
    EXPECT_FALSE(caps.supports_mtp_indexer_share);

    const auto inferred_policy = mtp::queryDraftInputPolicy(scope["legacy"]);
    EXPECT_TRUE(inferred_policy.shift_prefill_tokens);
    EXPECT_TRUE(inferred_policy.shift_prefill_positions);
    EXPECT_EQ(inferred_policy.multimodal_shift_mode, mtp::MultimodalShiftMode::SHIFT_AFTER_TARGET);
    EXPECT_TRUE(inferred_policy.has_prepare_draft_prefill_hook);
    EXPECT_FALSE(inferred_policy.has_explicit_draft_input_policy);

    const auto enum_policy = mtp::queryDraftInputPolicy(scope["enum_policy"]);
    EXPECT_FALSE(enum_policy.shift_prefill_tokens);
    EXPECT_FALSE(enum_policy.shift_prefill_positions);
    EXPECT_EQ(enum_policy.multimodal_shift_mode, mtp::MultimodalShiftMode::PYTHON_HOOK);
    EXPECT_TRUE(enum_policy.has_prepare_draft_prefill_hook);
    EXPECT_TRUE(enum_policy.has_explicit_draft_input_policy);

    EXPECT_THROW(mtp::queryDraftInputPolicy(scope["invalid_policy"]), std::exception);
}

TEST_F(PySpeculativeCapabilitiesTest, ParsesF5CapabilitiesAndInvokesPythonSampleMethod) {
    py::dict scope = py::globals().attr("copy")();
    py::exec(R"(
from types import SimpleNamespace

class DelegatedSamplerModel:
    def __init__(self):
        self.calls = []

    def get_speculative_capabilities(self):
        return {
            "propose_method": "forward_propose",
            "owns_draft_sampling": True,
            "skips_lm_head_on_propose": True,
            "sample_method": "sample_draft",
        }

    def sample_draft(self, propose_output, sampling_ctx):
        self.calls.append((
            propose_output.hidden_states is None,
            sampling_ctx.do_sample,
            sampling_ctx.draft_vocab_size,
            sampling_ctx.valid_vocab_size,
            bool(sampling_ctx.point_mass_greedy),
            sampling_ctx.propose_step,
        ))
        return SimpleNamespace(
            draft_tokens=None,
            draft_probs=None,
            token_ids_are_point_mass=True,
        )

model = DelegatedSamplerModel()
)",
             scope);

    const auto caps = readPySpeculativeCapabilities(scope["model"]);
    EXPECT_TRUE(caps.owns_draft_sampling);
    EXPECT_TRUE(caps.skips_lm_head_on_propose);
    EXPECT_EQ(caps.sample_method, "sample_draft");

    GptModelOutputs     propose_out;
    DraftSamplingInputs sampling_inputs;
    sampling_inputs.do_sample = true;

    const auto sampled = invokePythonDraftSampleMethod(scope["model"],
                                                       caps.sample_method,
                                                       propose_out,
                                                       sampling_inputs,
                                                       /*draft_vocab_size=*/8,
                                                       /*valid_vocab_size=*/6,
                                                       /*point_mass_greedy=*/true,
                                                       /*d2t_map=*/torch::Tensor(),
                                                       /*propose_step=*/3);
    EXPECT_FALSE(sampled.draft_tokens.defined());
    EXPECT_FALSE(sampled.draft_probs.defined());
    EXPECT_TRUE(sampled.draft_token_ids_are_point_mass);

    py::list calls = scope["model"].attr("calls");
    ASSERT_EQ(py::len(calls), 1u);
    auto entry = calls[0].cast<py::tuple>();
    EXPECT_TRUE(entry[0].cast<bool>());
    EXPECT_TRUE(entry[1].cast<bool>());
    EXPECT_EQ(entry[2].cast<size_t>(), 8u);
    EXPECT_EQ(entry[3].cast<int64_t>(), 6);
    EXPECT_TRUE(entry[4].cast<bool>());
    EXPECT_EQ(entry[5].cast<int64_t>(), 3);
}

TEST_F(PySpeculativeCapabilitiesTest, InitializeDraftResourcesPassesExpectedFields) {
    py::dict scope;
    py::exec(R"(
class ResourceModel:
    def __init__(self):
        self.calls = []
    def initialize_draft_resources(self, resources):
        self.calls.append((
            resources.max_target_n_blocks,
            resources.shared_target_kv_aliased,
            resources.is_commit_wrapper,
        ))

model = ResourceModel()
)",
             py::globals(),
             scope);

    initializePythonDraftResources(scope["model"], /*max_target_n_blocks=*/42, /*shared_target_kv_aliased=*/true, true);
    py::list calls = scope["model"].attr("calls");
    ASSERT_EQ(py::len(calls), 1u);
    auto entry = calls[0].cast<py::tuple>();
    EXPECT_EQ(entry[0].cast<int64_t>(), 42);
    EXPECT_TRUE(entry[1].cast<bool>());
    EXPECT_TRUE(entry[2].cast<bool>());
}

}  // namespace
}  // namespace rtp_llm
