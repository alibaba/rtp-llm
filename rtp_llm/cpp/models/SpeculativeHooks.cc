#include "rtp_llm/cpp/models/SpeculativeHooks.h"

#include <pybind11/stl.h>
#include <utility>

#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace py = pybind11;

namespace rtp_llm {

namespace {

bool hasCallableAttr(const py::object& obj, const char* name) {
    return obj && !obj.is_none() && py::hasattr(obj, name) && PyCallable_Check(obj.attr(name).ptr()) != 0;
}

bool tryGetField(const py::object& container, const char* key, py::object& out) {
    if (!container || container.is_none()) {
        return false;
    }
    if (py::isinstance<py::dict>(container)) {
        py::dict d = container.cast<py::dict>();
        if (!d.contains(key)) {
            return false;
        }
        out = d[key];
        return true;
    }
    if (py::hasattr(container, key)) {
        out = container.attr(key);
        return true;
    }
    return false;
}

template<typename T>
void readFieldOrDefault(const py::object& container, const char* key, T& dst) {
    py::object val;
    if (tryGetField(container, key, val) && !val.is_none()) {
        dst = val.cast<T>();
    }
}

template<typename T>
void readOptionalField(const py::object& container, const char* key, std::optional<T>& dst) {
    py::object val;
    if (!tryGetField(container, key, val)) {
        return;
    }
    if (val.is_none()) {
        dst = std::nullopt;
    } else {
        dst = val.cast<T>();
    }
}

std::string extractModeString(const py::object& val) {
    if (py::hasattr(val, "value")) {
        return val.attr("value").cast<std::string>();
    }
    return val.cast<std::string>();
}

}  // namespace

PySpeculativeCapabilities readPySpeculativeCapabilities(const py::object& py_model) {
    PySpeculativeCapabilities caps;
    if (!py_model || py_model.is_none()) {
        return caps;
    }
    py::gil_scoped_acquire gil;

    if (hasCallableAttr(py_model, "get_speculative_capabilities")) {
        py::object caps_obj = py_model.attr("get_speculative_capabilities")();
        if (caps_obj.is_none()) {
            return caps;
        }
        {
            py::object val;
            if (tryGetField(caps_obj, "propose_method", val) && !val.is_none()) {
                auto method = val.cast<std::string>();
                if (!method.empty()) {
                    caps.propose_method = std::move(method);
                }
            }
        }
        {
            py::object val;
            if (tryGetField(caps_obj, "commit_method", val)) {
                if (val.is_none()) {
                    caps.commit_method = std::nullopt;
                } else {
                    auto method = val.cast<std::string>();
                    caps.commit_method = method.empty() ? std::nullopt : std::optional<std::string>(std::move(method));
                }
            }
        }
        readFieldOrDefault(caps_obj, "owns_draft_sampling", caps.owns_draft_sampling);
        readFieldOrDefault(caps_obj, "skips_lm_head_on_propose", caps.skips_lm_head_on_propose);
        {
            py::object val;
            if (tryGetField(caps_obj, "sample_method", val) && !val.is_none()) {
                caps.sample_method = val.cast<std::string>();
            }
        }
        readFieldOrDefault(caps_obj, "skip_post_layers_on_commit", caps.skip_post_layers_on_commit);
        readFieldOrDefault(caps_obj, "needs_target_verify_seq_len_plus_1", caps.needs_target_verify_seq_len_plus_1);
        readOptionalField(caps_obj, "needs_context_total_kv_length", caps.needs_context_total_kv_length);
        readFieldOrDefault(caps_obj, "eager_outputs_owned", caps.eager_outputs_owned);
        readFieldOrDefault(caps_obj, "cuda_graph_input_hidden_size", caps.cuda_graph_input_hidden_size);
        readOptionalField(caps_obj, "cuda_graph_position_id_len_factor", caps.cuda_graph_position_id_len_factor);
        readFieldOrDefault(
            caps_obj, "cuda_graph_draft_prefill_uses_request_lanes", caps.cuda_graph_draft_prefill_uses_request_lanes);
        readOptionalField(caps_obj, "cuda_graph_propose_tokens_per_bs", caps.cuda_graph_propose_tokens_per_bs);
        readOptionalField(caps_obj, "cuda_graph_commit_tokens_per_bs", caps.cuda_graph_commit_tokens_per_bs);
        readFieldOrDefault(caps_obj, "supports_mtp_indexer_share", caps.supports_mtp_indexer_share);
        readFieldOrDefault(caps_obj, "mtp_indexer_topk", caps.mtp_indexer_topk);
        readFieldOrDefault(
            caps_obj, "requires_prefill_role_for_speculative_cp", caps.requires_prefill_role_for_speculative_cp);
        readFieldOrDefault(caps_obj, "supports_shared_target_kv", caps.supports_shared_target_kv);
        readFieldOrDefault(caps_obj, "shared_target_kv_layers", caps.shared_target_kv_layers);
        if (!caps.shared_target_kv_layers.empty()) {
            caps.supports_shared_target_kv = true;
        }
        readFieldOrDefault(caps_obj, "supports_cuda_graph_clone", caps.supports_cuda_graph_clone);
        readFieldOrDefault(caps_obj, "supports_mega_moe_buffer_share", caps.supports_mega_moe_buffer_share);
        readOptionalField(caps_obj, "keep_full_model_config_in_init", caps.keep_full_model_config_in_init);
        readOptionalField(caps_obj, "single_module_only_in_init", caps.single_module_only_in_init);
        return caps;
    }

    // Legacy fallback for raw Python test mocks that do not inherit GptModelBase.
    if (hasCallableAttr(py_model, "forward_propose")) {
        caps.propose_method = "forward_propose";
    }
    if (hasCallableAttr(py_model, "forward_commit")) {
        caps.commit_method = "forward_commit";
    }
    if (hasCallableAttr(py_model, "needs_target_verify_seq_len_plus_1")) {
        caps.needs_target_verify_seq_len_plus_1 = py_model.attr("needs_target_verify_seq_len_plus_1")().cast<bool>();
    }
    if (hasCallableAttr(py_model, "needs_context_total_kv_length")) {
        caps.needs_context_total_kv_length = py_model.attr("needs_context_total_kv_length")().cast<bool>();
    }
    if (hasCallableAttr(py_model, "eager_outputs_owned")) {
        caps.eager_outputs_owned = py_model.attr("eager_outputs_owned")().cast<bool>();
    }
    if (hasCallableAttr(py_model, "cuda_graph_input_hidden_size")) {
        caps.cuda_graph_input_hidden_size = py_model.attr("cuda_graph_input_hidden_size")().cast<int64_t>();
    }
    if (hasCallableAttr(py_model, "cuda_graph_position_id_len_factor")) {
        caps.cuda_graph_position_id_len_factor = py_model.attr("cuda_graph_position_id_len_factor")().cast<int>();
    }
    if (hasCallableAttr(py_model, "cuda_graph_draft_prefill_uses_request_lanes")) {
        caps.cuda_graph_draft_prefill_uses_request_lanes =
            py_model.attr("cuda_graph_draft_prefill_uses_request_lanes")().cast<bool>();
    }
    if (hasCallableAttr(py_model, "skips_lm_head_on_propose")) {
        caps.skips_lm_head_on_propose = py_model.attr("skips_lm_head_on_propose")().cast<bool>();
    }
    caps.supports_cuda_graph_clone = hasCallableAttr(py_model, "clone_for_cuda_graph");
    if (hasCallableAttr(py_model, "shared_target_kv_layers")) {
        caps.shared_target_kv_layers =
            py_model.attr("shared_target_kv_layers")().cast<std::map<std::string, std::vector<int64_t>>>();
        caps.supports_shared_target_kv = !caps.shared_target_kv_layers.empty();
    }
    return caps;
}

std::string resolvePyModelForwardMethod(PyModelRole role, const PySpeculativeCapabilities& caps) {
    switch (role) {
        case PyModelRole::DRAFT_PROPOSE:
            return caps.propose_method.empty() ? std::string("forward") : caps.propose_method;
        case PyModelRole::DRAFT_COMMIT:
            return (caps.commit_method.has_value() && !caps.commit_method->empty()) ? *caps.commit_method :
                                                                                      std::string("forward");
        case PyModelRole::STANDARD:
        default:
            return "forward";
    }
}

bool resolveNeedsContextTotalKvLength(PyModelRole role, const PySpeculativeCapabilities& caps) {
    return caps.needs_context_total_kv_length.value_or(role == PyModelRole::STANDARD);
}

bool resolveEagerOutputsOwned(PyModelRole role, const PySpeculativeCapabilities& caps) {
    return (role == PyModelRole::DRAFT_COMMIT) || caps.eager_outputs_owned;
}

bool resolveSkipPostLayersOnCommit(PyModelRole role, const PySpeculativeCapabilities& caps) {
    return (role == PyModelRole::DRAFT_COMMIT) && caps.skip_post_layers_on_commit;
}

int resolveGraphNumTokensPerBs(PyModelRole                       role,
                               const PySpeculativeCapabilities&  caps,
                               bool                              is_prefill_cuda_graph_mode,
                               const SpeculativeExecutionConfig& sp_config,
                               int64_t                           max_seq_len,
                               size_t                            model_id) {
    if (role == PyModelRole::DRAFT_PROPOSE) {
        return caps.cuda_graph_propose_tokens_per_bs.value_or(
            static_cast<int>(sp_config.gen_num_per_cycle) + static_cast<int>(!sp_config.sp_dspark_sample_from_anchor));
    }
    if (role == PyModelRole::DRAFT_COMMIT) {
        return caps.cuda_graph_commit_tokens_per_bs.value_or(static_cast<int>(sp_config.gen_num_per_cycle) + 1);
    }
    if (is_prefill_cuda_graph_mode && sp_config.type == SP_TYPE_NONE) {
        return static_cast<int>(max_seq_len);
    }
    if (sp_config.type != SP_TYPE_NONE && sp_config.gen_num_per_cycle > 0
        && (!model_id || is_prefill_cuda_graph_mode)) {
        return static_cast<int>(sp_config.gen_num_per_cycle) + 1;
    }
    return 1;
}

void initializePythonDraftResources(const py::object& py_sp_model,
                                    int64_t           max_target_n_blocks,
                                    bool              shared_target_kv_aliased,
                                    bool              is_commit_wrapper) {
    if (!py_sp_model || py_sp_model.is_none()) {
        return;
    }
    py::gil_scoped_acquire gil;
    if (!hasCallableAttr(py_sp_model, "initialize_draft_resources")) {
        return;
    }
    torch_ext::PyDraftInitResources resources;
    resources.max_target_n_blocks      = max_target_n_blocks;
    resources.shared_target_kv_aliased = shared_target_kv_aliased;
    resources.is_commit_wrapper        = is_commit_wrapper;

    py::object py_resources;
    if (py::detail::get_type_info(typeid(torch_ext::PyDraftInitResources), /*throw_if_missing=*/false) != nullptr) {
        py_resources = py::cast(resources);
    } else {
        py_resources = py::module_::import("types").attr("SimpleNamespace")(
            py::arg("max_target_n_blocks")      = max_target_n_blocks,
            py::arg("shared_target_kv_aliased") = shared_target_kv_aliased,
            py::arg("is_commit_wrapper")        = is_commit_wrapper);
    }
    py_sp_model.attr("initialize_draft_resources")(py_resources);
}

GptModelOutputs invokePythonDraftSampleMethod(const py::object&    py_model,
                                              const std::string&         sample_method,
                                              const GptModelOutputs&     propose_output,
                                              const DraftSamplingInputs& sampling_inputs,
                                              size_t                     draft_vocab_size,
                                              int64_t                    valid_vocab_size,
                                              bool                       point_mass_greedy,
                                              const torch::Tensor&       d2t_map,
                                              int64_t                    propose_step) {
    RTP_LLM_CHECK_WITH_INFO(py_model && !py_model.is_none(),
                            "invokePythonDraftSampleMethod requires a non-None Python draft model");
    RTP_LLM_CHECK_WITH_INFO(!sample_method.empty(),
                            "invokePythonDraftSampleMethod requires a non-empty sample_method");
    py::gil_scoped_acquire gil;
    RTP_LLM_CHECK_WITH_INFO(hasCallableAttr(py_model, sample_method.c_str()),
                            "Python draft model lacks callable sample_method '%s'",
                            sample_method.c_str());

    torch_ext::PyModelOutputs py_propose_out(propose_output.hidden_states,
                                             propose_output.mtp_target_hidden_states,
                                             propose_output.pp_intermediates,
                                             propose_output.logits,
                                             propose_output.draft_tokens,
                                             propose_output.draft_probs,
                                             propose_output.draft_token_ids_are_point_mass);

    py::object py_out_arg;
    if (py::detail::get_type_info(typeid(torch_ext::PyModelOutputs), /*throw_if_missing=*/false) != nullptr) {
        py_out_arg = py::cast(std::move(py_propose_out));
    } else {
        py_out_arg = py::module_::import("types").attr("SimpleNamespace")(
            py::arg("hidden_states") = propose_output.hidden_states.defined() ? py::cast(propose_output.hidden_states) :
                                                                                py::none(),
            py::arg("mtp_target_hidden_states") = propose_output.mtp_target_hidden_states.defined() ?
                                                      py::cast(propose_output.mtp_target_hidden_states) :
                                                      py::none(),
            py::arg("logits")       = propose_output.logits.defined() ? py::cast(propose_output.logits) : py::none(),
            py::arg("draft_tokens") = propose_output.draft_tokens.defined() ? py::cast(propose_output.draft_tokens) :
                                                                              py::none(),
            py::arg("draft_probs")  = propose_output.draft_probs.defined() ? py::cast(propose_output.draft_probs) :
                                                                             py::none(),
            py::arg("draft_token_ids_are_point_mass") = propose_output.draft_token_ids_are_point_mass);
    }

    py::object ctx_ctor;
    try {
        ctx_ctor = py::module_::import("rtp_llm.models_py.speculative.draft_interface").attr("DraftSamplingContext");
    } catch (const py::error_already_set&) {
        ctx_ctor = py::module_::import("types").attr("SimpleNamespace");
    }
    py::object py_ctx = ctx_ctor(
        py::arg("anchors")      = sampling_inputs.anchors.defined() ? py::cast(sampling_inputs.anchors) : py::none(),
        py::arg("temperatures") = sampling_inputs.temperatures.defined() ? py::cast(sampling_inputs.temperatures) :
                                                                         py::none(),
        py::arg("do_sample")        = sampling_inputs.do_sample,
        py::arg("top_k")            = sampling_inputs.top_k.defined() ? py::cast(sampling_inputs.top_k) : py::none(),
        py::arg("top_p")            = sampling_inputs.top_p.defined() ? py::cast(sampling_inputs.top_p) : py::none(),
        py::arg("draft_vocab_size") = draft_vocab_size,
        py::arg("valid_vocab_size") = valid_vocab_size,
        py::arg("point_mass_greedy") = point_mass_greedy,
        py::arg("d2t_map")           = d2t_map.defined() ? py::cast(d2t_map) : py::none(),
        py::arg("propose_step")      = propose_step);

    py::object ret = py_model.attr(sample_method.c_str())(py_out_arg, py_ctx);
    RTP_LLM_CHECK_WITH_INFO(
        ret && !ret.is_none(), "Python sample_method '%s' returned None", sample_method.c_str());

    GptModelOutputs out;
    if (py::detail::get_type_info(typeid(torch_ext::PyModelOutputs), /*throw_if_missing=*/false) != nullptr
        && py::isinstance<torch_ext::PyModelOutputs>(ret)) {
        const auto& py_ret                 = ret.cast<const torch_ext::PyModelOutputs&>();
        out.hidden_states                  = py_ret.hidden_states;
        out.all_hidden_states              = py_ret.hidden_states;
        out.mtp_target_hidden_states       = py_ret.mtp_target_hidden_states;
        out.pp_intermediates               = py_ret.pp_intermediates;
        out.logits                         = py_ret.logits;
        out.draft_tokens                   = py_ret.draft_tokens;
        out.draft_probs                    = py_ret.draft_probs;
        out.draft_token_ids_are_point_mass = py_ret.draft_token_ids_are_point_mass;
        return out;
    }

    auto read_optional_tensor = [&ret](const char* key, torch::Tensor& dst) {
        py::object val;
        if (tryGetField(ret, key, val) && !val.is_none()) {
            dst = val.cast<torch::Tensor>();
        }
    };
    read_optional_tensor("hidden_states", out.hidden_states);
    out.all_hidden_states = out.hidden_states;
    read_optional_tensor("mtp_target_hidden_states", out.mtp_target_hidden_states);
    read_optional_tensor("logits", out.logits);
    read_optional_tensor("draft_tokens", out.draft_tokens);
    read_optional_tensor("draft_probs", out.draft_probs);
    readFieldOrDefault(ret, "draft_token_ids_are_point_mass", out.draft_token_ids_are_point_mass);
    readFieldOrDefault(ret, "token_ids_are_point_mass", out.draft_token_ids_are_point_mass);
    return out;
}

namespace mtp {

std::string multimodalShiftModeToString(MultimodalShiftMode mode) {
    switch (mode) {
        case MultimodalShiftMode::SHIFT_AFTER_TARGET:
            return "shift_after_target";
        case MultimodalShiftMode::SKIP_MIDDLE_CHUNK_SHIFT:
            return "skip_middle_chunk_shift";
        case MultimodalShiftMode::PYTHON_HOOK:
            return "python_hook";
        case MultimodalShiftMode::NONE:
            return "none";
    }
    return "shift_after_target";
}

MultimodalShiftMode parseMultimodalShiftMode(const std::string& mode_str) {
    if (mode_str == "shift_after_target") {
        return MultimodalShiftMode::SHIFT_AFTER_TARGET;
    }
    if (mode_str == "skip_middle_chunk_shift") {
        return MultimodalShiftMode::SKIP_MIDDLE_CHUNK_SHIFT;
    }
    if (mode_str == "python_hook") {
        return MultimodalShiftMode::PYTHON_HOOK;
    }
    if (mode_str == "none") {
        return MultimodalShiftMode::NONE;
    }
    RTP_LLM_CHECK_WITH_INFO(false, "Unknown multimodal_shift_mode: %s", mode_str.c_str());
    return MultimodalShiftMode::SHIFT_AFTER_TARGET;
}

DraftInputPolicy queryDraftInputPolicy(const py::object& py_sp_model) {
    DraftInputPolicy policy;
    if (!py_sp_model || py_sp_model.is_none()) {
        return policy;
    }
    py::gil_scoped_acquire gil;

    const bool has_hook_method = hasCallableAttr(py_sp_model, "prepare_draft_prefill_inputs");
    if (hasCallableAttr(py_sp_model, "get_draft_input_policy")) {
        bool is_default_gpt_base = false;
        {
            py::dict modules = py::module_::import("sys").attr("modules").cast<py::dict>();
            if (modules.contains("rtp_llm.models_py.model_desc.module_base")) {
                py::object base_mod = modules["rtp_llm.models_py.model_desc.module_base"];
                if (py::hasattr(base_mod, "GptModelBase")) {
                    py::object base_cls = base_mod.attr("GptModelBase");
                    py::object obj_cls  = py::type::of(py_sp_model);
                    if (py::hasattr(base_cls, "get_draft_input_policy")
                        && py::hasattr(obj_cls, "get_draft_input_policy")) {
                        is_default_gpt_base =
                            obj_cls.attr("get_draft_input_policy").is(base_cls.attr("get_draft_input_policy"));
                    }
                }
            }
        }
        policy.has_explicit_draft_input_policy = !is_default_gpt_base;
        py::object policy_obj                  = py_sp_model.attr("get_draft_input_policy")();
        if (!policy_obj.is_none()) {
            readFieldOrDefault(policy_obj, "shift_prefill_tokens", policy.shift_prefill_tokens);
            readFieldOrDefault(policy_obj, "shift_prefill_positions", policy.shift_prefill_positions);
            readFieldOrDefault(policy_obj, "has_prepare_draft_prefill_hook", policy.has_prepare_draft_prefill_hook);
            py::object mode_val;
            if (tryGetField(policy_obj, "multimodal_shift_mode", mode_val) && !mode_val.is_none()) {
                policy.multimodal_shift_mode = parseMultimodalShiftMode(extractModeString(mode_val));
            }
        }
    } else if (has_hook_method) {
        policy.has_prepare_draft_prefill_hook = true;
    }

    RTP_LLM_CHECK_WITH_INFO(!policy.has_prepare_draft_prefill_hook || has_hook_method,
                            "DraftInputPolicy sets has_prepare_draft_prefill_hook=true, but Python draft model lacks "
                            "callable prepare_draft_prefill_inputs");
    RTP_LLM_CHECK_WITH_INFO(policy.multimodal_shift_mode != MultimodalShiftMode::PYTHON_HOOK
                                || policy.has_prepare_draft_prefill_hook,
                            "multimodal_shift_mode='python_hook' requires has_prepare_draft_prefill_hook=true");
    return policy;
}

void invokePythonDraftPrefillHook(const py::object&              py_sp_model,
                                  GptModelInputs&                draft_input,
                                  const DraftPrefillHookContext& ctx,
                                  TensorHolder&                  host_holder) {
    RTP_LLM_CHECK_WITH_INFO(py_sp_model && !py_sp_model.is_none(),
                            "invokePythonDraftPrefillHook requires a non-None Python draft model");
    py::gil_scoped_acquire gil;
    RTP_LLM_CHECK_WITH_INFO(hasCallableAttr(py_sp_model, "prepare_draft_prefill_inputs"),
                            "Python draft model lacks callable prepare_draft_prefill_inputs");

    torch_ext::PyModelInputs py_inputs;
    py_inputs.input_ids                              = draft_input.combo_tokens;
    py_inputs.input_hiddens                          = draft_input.last_hidden_states;
    py_inputs.combo_position_ids                     = draft_input.combo_position_ids;
    py_inputs.embedding_inputs.combo_tokens_type_ids = draft_input.combo_tokens_type_ids;
    py_inputs.embedding_inputs.text_tokens_mask      = draft_input.text_tokens_mask;
    py_inputs.multimodal_inputs.mm_features_spans    = draft_input.mm_features_spans;
    py_inputs.multimodal_inputs.mm_features_locs     = draft_input.mm_features_locs;
    if (draft_input.multimodal_features.has_value()) {
        py_inputs.multimodal_inputs.multimodal_features = *draft_input.multimodal_features;
    }
    if (draft_input.mm_extra_input.has_value()) {
        py_inputs.multimodal_inputs.mm_extra_input = *draft_input.mm_extra_input;
    }
    py_inputs.engram_token_windows                   = draft_input.engram_token_windows;
    py_inputs.need_all_logits                        = draft_input.need_all_logits;
    py_inputs.need_all_hidden_states                 = draft_input.need_all_hidden_states;
    py_inputs.capture_hidden_states                  = draft_input.capture_hidden_states;
    py_inputs.attention_inputs.is_prefill            = true;
    py_inputs.attention_inputs.is_target_verify      = draft_input.is_target_verify;
    py_inputs.attention_inputs.is_draft_extend       = draft_input.is_draft_extend;
    py_inputs.attention_inputs.input_lengths         = draft_input.input_lengths;
    py_inputs.attention_inputs.prefix_lengths        = draft_input.prefix_lengths;
    py_inputs.attention_inputs.sequence_lengths      = draft_input.sequence_lengths;
    py_inputs.attention_inputs.combo_position_ids    = draft_input.combo_position_ids;
    py_inputs.attention_inputs.mtp_indexer_seed_rows = draft_input.lm_output_indexes;

    py::object py_inputs_obj = py::cast(std::move(py_inputs));

    py::dict py_ctx;
    py_ctx["sampled_token_ids"] = ctx.sampled_token_ids.defined() ? py::cast(ctx.sampled_token_ids) : py::none();
    py_ctx["next_position_ids"] = ctx.next_position_ids.defined() ? py::cast(ctx.next_position_ids) : py::none();
    py_ctx["position_id_len_factor"] = ctx.position_id_len_factor;
    py_ctx["has_middle_chunk"]       = ctx.has_middle_chunk;
    py_ctx["is_multimodal"]          = ctx.is_multimodal;
    py_ctx["lm_output_indexes"]      = ctx.lm_output_indexes.defined() ? py::cast(ctx.lm_output_indexes) : py::none();
    py_ctx["middle_chunk_boundary_tokens"] =
        ctx.middle_chunk_boundary_tokens.defined() ? py::cast(ctx.middle_chunk_boundary_tokens) : py::none();
    py_ctx["shift_prefill_tokens"]    = ctx.policy.shift_prefill_tokens;
    py_ctx["shift_prefill_positions"] = ctx.policy.shift_prefill_positions;
    py_ctx["multimodal_shift_mode"]   = multimodalShiftModeToString(ctx.policy.multimodal_shift_mode);

    py::object ret = py_sp_model.attr("prepare_draft_prefill_inputs")(py_inputs_obj, py_ctx);
    const auto& updated = ret.is_none() ? py_inputs_obj.cast<const torch_ext::PyModelInputs&>() :
                                          ret.cast<const torch_ext::PyModelInputs&>();

    auto hold_cpu = [&host_holder](torch::Tensor t) -> torch::Tensor {
        if (t.defined() && t.device().is_cpu()) {
            if (!t.is_contiguous()) {
                t = t.contiguous();
            }
            host_holder.hold_host(t);
        }
        return t;
    };
    auto pin_and_hold_cpu = [&host_holder](torch::Tensor t) -> torch::Tensor {
        if (t.defined() && t.device().is_cpu()) {
            if (!t.is_contiguous()) {
                t = t.contiguous();
            }
            if (!t.is_pinned()) {
                t = t.pin_memory();
            }
            host_holder.hold_host(t);
        }
        return t;
    };

    draft_input.combo_tokens       = hold_cpu(updated.input_ids);
    draft_input.last_hidden_states = updated.input_hiddens;

    auto pos = updated.combo_position_ids;
    if (!pos.defined()
        || (draft_input.combo_position_ids.defined() && updated.attention_inputs.combo_position_ids.defined()
            && pos.is_same(draft_input.combo_position_ids)
            && !updated.attention_inputs.combo_position_ids.is_same(draft_input.combo_position_ids))) {
        pos = updated.attention_inputs.combo_position_ids;
    }
    draft_input.combo_position_ids    = pin_and_hold_cpu(std::move(pos));
    draft_input.combo_tokens_type_ids = hold_cpu(updated.embedding_inputs.combo_tokens_type_ids);
    draft_input.text_tokens_mask      = hold_cpu(updated.embedding_inputs.text_tokens_mask);
    draft_input.mm_features_spans     = hold_cpu(updated.multimodal_inputs.mm_features_spans);
    draft_input.mm_features_locs      = hold_cpu(updated.multimodal_inputs.mm_features_locs);

    if (!updated.multimodal_inputs.multimodal_features.empty()) {
        std::vector<torch::Tensor> feats;
        feats.reserve(updated.multimodal_inputs.multimodal_features.size());
        for (const auto& f : updated.multimodal_inputs.multimodal_features) {
            feats.push_back(hold_cpu(f));
        }
        draft_input.multimodal_features = std::move(feats);
    } else {
        draft_input.multimodal_features.reset();
    }
    if (!updated.multimodal_inputs.mm_extra_input.empty()) {
        std::vector<torch::Tensor> extras;
        extras.reserve(updated.multimodal_inputs.mm_extra_input.size());
        for (const auto& e : updated.multimodal_inputs.mm_extra_input) {
            extras.push_back(hold_cpu(e));
        }
        draft_input.mm_extra_input = std::move(extras);
    } else {
        draft_input.mm_extra_input.reset();
    }

    draft_input.engram_token_windows   = hold_cpu(updated.engram_token_windows);
    draft_input.need_all_logits        = updated.need_all_logits;
    draft_input.need_all_hidden_states = updated.need_all_hidden_states;

    if (updated.attention_inputs.input_lengths.defined()) {
        draft_input.input_lengths = pin_and_hold_cpu(updated.attention_inputs.input_lengths);
    }
    if (updated.attention_inputs.prefix_lengths.defined()) {
        draft_input.prefix_lengths = pin_and_hold_cpu(updated.attention_inputs.prefix_lengths);
    }
    if (updated.attention_inputs.sequence_lengths.defined()) {
        draft_input.sequence_lengths = pin_and_hold_cpu(updated.attention_inputs.sequence_lengths);
    }
    if (updated.attention_inputs.mtp_indexer_seed_rows.defined()) {
        draft_input.lm_output_indexes = pin_and_hold_cpu(updated.attention_inputs.mtp_indexer_seed_rows);
    }
}

}  // namespace mtp
}  // namespace rtp_llm
