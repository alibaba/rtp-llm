#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <pybind11/pybind11.h>
#include <torch/torch.h>

#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/models_py/bindings/OpDefs.h"
#include "rtp_llm/models_py/bindings/core/OpData.h"
#include "rtp_llm/models_py/bindings/core/TensorHolder.h"

namespace rtp_llm {

enum class PyModelRole : uint8_t {
    STANDARD      = 0,
    DRAFT_PROPOSE = 1,
    DRAFT_COMMIT  = 2,
};

struct PySpeculativeCapabilities {
    std::string                                 propose_method{"forward"};
    std::optional<std::string>                  commit_method;
    bool                                        owns_draft_sampling{false};
    bool                                        skips_lm_head_on_propose{false};
    std::string                                 sample_method;
    bool                                        skip_post_layers_on_commit{true};
    bool                                        needs_target_verify_seq_len_plus_1{true};
    std::optional<bool>                         needs_context_total_kv_length;
    bool                                        eager_outputs_owned{false};
    int64_t                                     cuda_graph_input_hidden_size{0};
    std::optional<int>                          cuda_graph_position_id_len_factor;
    bool                                        cuda_graph_draft_prefill_uses_request_lanes{false};
    std::optional<int>                          cuda_graph_propose_tokens_per_bs;
    std::optional<int>                          cuda_graph_commit_tokens_per_bs;
    bool                                        supports_mtp_indexer_share{false};
    int64_t                                     mtp_indexer_topk{0};
    bool                                        requires_prefill_role_for_speculative_cp{false};
    bool                                        supports_shared_target_kv{false};
    std::map<std::string, std::vector<int64_t>> shared_target_kv_layers;
    bool                                        supports_cuda_graph_clone{false};
    bool                                        supports_mega_moe_buffer_share{false};
    std::optional<bool>                         keep_full_model_config_in_init;
    std::optional<bool>                         single_module_only_in_init;
};

PySpeculativeCapabilities readPySpeculativeCapabilities(const pybind11::object& py_model);

std::string resolvePyModelForwardMethod(PyModelRole role, const PySpeculativeCapabilities& caps);
bool        resolveNeedsContextTotalKvLength(PyModelRole role, const PySpeculativeCapabilities& caps);
bool        resolveEagerOutputsOwned(PyModelRole role, const PySpeculativeCapabilities& caps);
bool        resolveSkipPostLayersOnCommit(PyModelRole role, const PySpeculativeCapabilities& caps);
int         resolveGraphNumTokensPerBs(PyModelRole                       role,
                                       const PySpeculativeCapabilities&  caps,
                                       bool                              is_prefill_cuda_graph_mode,
                                       const SpeculativeExecutionConfig& sp_config,
                                       int64_t                           max_seq_len,
                                       size_t                            model_id);

void initializePythonDraftResources(const pybind11::object& py_sp_model,
                                    int64_t                 max_target_n_blocks,
                                    bool                    shared_target_kv_aliased,
                                    bool                    is_commit_wrapper);

GptModelOutputs invokePythonDraftSampleMethod(const pybind11::object&    py_model,
                                              const std::string&         sample_method,
                                              const GptModelOutputs&     propose_output,
                                              const DraftSamplingInputs& sampling_inputs,
                                              size_t                     draft_vocab_size,
                                              int64_t                    valid_vocab_size,
                                              bool                       point_mass_greedy,
                                              const torch::Tensor&       d2t_map,
                                              int64_t                    propose_step);

namespace mtp {

enum class MultimodalShiftMode : uint8_t {
    SHIFT_AFTER_TARGET      = 0,
    SKIP_MIDDLE_CHUNK_SHIFT = 1,
    PYTHON_HOOK             = 2,
    NONE                    = 3,
};

struct DraftInputPolicy {
    bool                shift_prefill_tokens{true};
    bool                shift_prefill_positions{true};
    MultimodalShiftMode multimodal_shift_mode{MultimodalShiftMode::SHIFT_AFTER_TARGET};
    bool                has_prepare_draft_prefill_hook{false};
    bool                has_explicit_draft_input_policy{false};
};

struct ShiftedMultimodalInputs {
    torch::Tensor              text_tokens_mask;
    torch::Tensor              mm_features_locs;
    torch::Tensor              mm_features_spans;
    std::vector<torch::Tensor> multimodal_features;
    std::vector<torch::Tensor> mm_extra_input;
};

struct DraftPrefillHookContext {
    torch::Tensor    sampled_token_ids;
    torch::Tensor    next_position_ids;
    size_t           position_id_len_factor{1};
    bool             has_middle_chunk{false};
    bool             is_multimodal{false};
    torch::Tensor    lm_output_indexes;
    torch::Tensor    middle_chunk_boundary_tokens;
    DraftInputPolicy policy;
};

using DraftPrefillInputHook = std::function<void(
    GptModelInputs& /*draft_input*/, const DraftPrefillHookContext& /*ctx*/, TensorHolder& /*host_holder*/)>;

std::string         multimodalShiftModeToString(MultimodalShiftMode mode);
MultimodalShiftMode parseMultimodalShiftMode(const std::string& mode_str);

DraftInputPolicy queryDraftInputPolicy(const pybind11::object& py_sp_model);

void invokePythonDraftPrefillHook(const pybind11::object&        py_sp_model,
                                  GptModelInputs&                draft_input,
                                  const DraftPrefillHookContext& ctx,
                                  TensorHolder&                  host_holder);

}  // namespace mtp
}  // namespace rtp_llm
