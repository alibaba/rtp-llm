#include "rtp_llm/cpp/model_rpc/QueryConverter.h"
#include "rtp_llm/cpp/config/RoleTypes.h"

#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

#include "RPCPool.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/model_rpc/TensorPbConvert.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.pb.h"
#include "rtp_llm/cpp/utils/Logger.h"

#include <algorithm>

namespace rtp_llm {

#define TRANS_OPTIONAL(name)                                                                                           \
    if (config_proto->has_##name()) {                                                                                  \
        generate_config->name = config_proto->name().value();                                                          \
    }

namespace {

RoleType checkedRoleType(int value, const char* field_name) {
    RTP_LLM_CHECK_WITH_INFO(value >= static_cast<int>(RoleType::PDFUSION)
                                && value <= static_cast<int>(RoleType::FRONTEND),
                            "unknown RoleAddrPB %s value: %d",
                            field_name,
                            value);
    return static_cast<RoleType>(value);
}

RoleType checkedRoleString(const std::string& value) {
    std::string       role   = value;
    const std::string prefix = "RoleType.";
    if (role.rfind(prefix, 0) == 0) {
        role = role.substr(prefix.size());
    }
    if (role == "PDFUSION") {
        return RoleType::PDFUSION;
    }
    if (role == "PREFILL") {
        return RoleType::PREFILL;
    }
    if (role == "DECODE") {
        return RoleType::DECODE;
    }
    if (role == "VIT") {
        return RoleType::VIT;
    }
    if (role == "FRONTEND") {
        return RoleType::FRONTEND;
    }
    RTP_LLM_FAIL("unknown RoleAddrPB role_str: %s", value.c_str());
}

RoleType transRoleAddrType(const RoleAddrPB& role_addr) {
    std::optional<RoleType> resolved;
    auto                    merge = [&resolved](RoleType candidate, const char* source) {
        RTP_LLM_CHECK_WITH_INFO(!resolved.has_value() || *resolved == candidate,
                                "conflicting RoleAddrPB role from %s: resolved=%d candidate=%d",
                                source,
                                resolved.has_value() ? static_cast<int>(*resolved) : -1,
                                static_cast<int>(candidate));
        resolved = candidate;
    };

    if (!role_addr.role_str().empty()) {
        merge(checkedRoleString(role_addr.role_str()), "role_str");
    }
    if (role_addr.role() != RoleAddrPB::PDFUSION) {
        merge(checkedRoleType(static_cast<int>(role_addr.role()), "role"), "role");
    }

    // In the original proto3 schema PDFUSION was enum value zero. Its field is
    // omitted on the wire, so an empty role encoding must retain that default.
    return resolved.value_or(RoleType::PDFUSION);
}

}  // namespace

int QueryConverter::resolveMaxNewTokens(const GenerateConfigPB& config_proto) {
    const int wire_max_new_tokens = config_proto.max_new_tokens();
    if (config_proto.prefill_only()) {
        if (wire_max_new_tokens != 0) {
            throw std::invalid_argument("prefill_only requires max_new_tokens to be 0, got "
                                        + std::to_string(wire_max_new_tokens));
        }
        if (config_proto.return_prompt_logits()) {
            throw std::invalid_argument("prefill_only cannot be combined with return_prompt_logits");
        }
    }
    if (wire_max_new_tokens < 0) {
        throw std::invalid_argument("max_new_tokens must be greater than or equal to 0, got "
                                    + std::to_string(wire_max_new_tokens));
    }
    if (config_proto.return_prompt_logits()) {
        return 1;
    }
    return wire_max_new_tokens;
}

std::shared_ptr<GenerateConfig> QueryConverter::transGenerateConfig(const GenerateConfigPB* config_proto) {
    std::shared_ptr<GenerateConfig> generate_config = std::make_shared<GenerateConfig>();
    generate_config->global_request_id              = config_proto->global_request_id();
    const int resolved_max_new_tokens               = resolveMaxNewTokens(*config_proto);
    generate_config->max_new_tokens                 = resolved_max_new_tokens;
    generate_config->min_new_tokens                 = config_proto->min_new_tokens();
    generate_config->num_beams                      = config_proto->num_beams();
    generate_config->variable_num_beams.resize(config_proto->variable_num_beams_size());
    memcpy(generate_config->variable_num_beams.data(),
           config_proto->variable_num_beams().data(),
           config_proto->variable_num_beams_size() * sizeof(int));
    generate_config->num_return_sequences = config_proto->num_return_sequences();
    generate_config->return_logits        = config_proto->return_logits();
    generate_config->return_prompt_logits = config_proto->return_prompt_logits();
    if (generate_config->return_prompt_logits) {
        generate_config->prompt_logits_top_k =
            config_proto->prompt_logits_top_k() > 0 ? config_proto->prompt_logits_top_k() : 64;
        generate_config->prompt_logits_start = config_proto->prompt_logits_start();
        generate_config->prompt_logits_end   = config_proto->prompt_logits_end();
        // Python client (GenerateConfig.return_target_logprob defaults true) always sets this
        // explicitly. proto3 unset bool = false, which is acceptable for raw gRPC clients
        // that explicitly opt out of target_logprobs.
        generate_config->return_target_logprob = config_proto->return_target_logprob();
    }
    generate_config->return_incremental        = config_proto->return_incremental();
    generate_config->return_hidden_states      = config_proto->return_hidden_states();
    generate_config->return_all_hidden_states  = config_proto->return_all_hidden_states();
    generate_config->hidden_states_cut_dim     = config_proto->hidden_states_cut_dim();
    generate_config->normalized_hidden_states  = config_proto->normalized_hidden_states();
    generate_config->calculate_loss            = config_proto->calculate_loss();
    generate_config->is_streaming              = config_proto->is_streaming();
    generate_config->frontend_metric_streaming = config_proto->frontend_metric_streaming();
    TRANS_OPTIONAL(aux_info);
    generate_config->timeout_ms           = config_proto->timeout_ms();
    generate_config->sp_edit              = config_proto->sp_edit();
    generate_config->force_disable_sp_run = config_proto->force_disable_sp_run();
    generate_config->force_sp_accept      = config_proto->force_sp_accept();
    generate_config->return_cum_log_probs = config_proto->return_cum_log_probs();
    if (config_proto->return_all_probs_mode() != 0) {
        // new client: explicit mode (offset 1). Clamp out-of-range values to NONE
        // so a malformed client can't synthesize an undefined ReturnAllProbsMode.
        int mode = config_proto->return_all_probs_mode() - 1;
        if (mode < static_cast<int>(ReturnAllProbsMode::NONE)
            || mode > static_cast<int>(ReturnAllProbsMode::ORIGINAL)) {
            mode = static_cast<int>(ReturnAllProbsMode::NONE);
        }
        generate_config->return_all_probs = static_cast<ReturnAllProbsMode>(mode);
    } else {
        // legacy client: only bool field set
        generate_config->return_all_probs =
            config_proto->return_all_probs() ? ReturnAllProbsMode::DEFAULT : ReturnAllProbsMode::NONE;
    }
    generate_config->return_softmax_probs  = config_proto->return_softmax_probs();
    generate_config->can_use_pd_separation = config_proto->can_use_pd_separation();
    generate_config->gen_timeline          = config_proto->gen_timeline();
    generate_config->profile_step          = config_proto->profile_step();
    generate_config->profile_trace_name    = config_proto->profile_trace_name();
    generate_config->ignore_eos            = config_proto->ignore_eos();
    generate_config->return_logprobs       = config_proto->return_logprobs();
    generate_config->top_logprobs          = static_cast<int>(config_proto->top_logprobs());
    generate_config->select_tokens_id.resize(config_proto->select_tokens_id_size());
    memcpy(generate_config->select_tokens_id.data(),
           config_proto->select_tokens_id().data(),
           config_proto->select_tokens_id_size() * sizeof(int));
    for (const auto& stop_words_proto : config_proto->stop_words_list().rows()) {
        std::vector<int> stop_words;
        for (const int value : stop_words_proto.values()) {
            stop_words.push_back(value);
        }
        generate_config->stop_words_list.push_back(stop_words);
    }

    for (const auto& token_id : config_proto->sp_advice_prompt_token_ids()) {
        generate_config->sp_advice_prompt_token_ids.push_back(token_id);
    }

    generate_config->top_k              = config_proto->top_k();
    generate_config->top_p              = config_proto->top_p();
    generate_config->temperature        = config_proto->temperature();
    generate_config->repetition_penalty = config_proto->repetition_penalty();
    generate_config->presence_penalty   = config_proto->presence_penalty();
    generate_config->frequency_penalty  = config_proto->frequency_penalty();
    generate_config->do_sample          = config_proto->do_sample();
    TRANS_OPTIONAL(no_repeat_ngram_size);
    TRANS_OPTIONAL(logits_index);
    TRANS_OPTIONAL(random_seed);
    TRANS_OPTIONAL(top_p_decay);
    TRANS_OPTIONAL(top_p_min);
    TRANS_OPTIONAL(top_p_reset_ids);
    TRANS_OPTIONAL(json_schema);
    TRANS_OPTIONAL(regex);
    TRANS_OPTIONAL(ebnf);
    TRANS_OPTIONAL(structural_tag);
    TRANS_OPTIONAL(task_id);
    TRANS_OPTIONAL(adapter_name);
    const bool legacy_in_think_mode = config_proto->in_think_mode();
    const int  thinking_mode        = static_cast<int>(config_proto->thinking_mode());
    generate_config->thinking_mode  = normalizeThinkingMode(thinking_mode);
    if (static_cast<int>(generate_config->thinking_mode) != thinking_mode) {
        RTP_LLM_LOG_WARNING("invalid thinking_mode value %d; using UNSPECIFIED", thinking_mode);
    }
    if (generate_config->thinking_mode == ThinkingMode::UNSPECIFIED) {
        generate_config->in_think_mode = legacy_in_think_mode;
    } else {
        generate_config->in_think_mode = generate_config->thinking_mode == ThinkingMode::ENABLED;
        if (generate_config->in_think_mode != legacy_in_think_mode) {
            RTP_LLM_LOG_WARNING("thinking_mode %d overrides conflicting in_think_mode %d",
                                static_cast<int>(generate_config->thinking_mode),
                                static_cast<int>(legacy_in_think_mode));
        }
    }
    generate_config->max_thinking_tokens = config_proto->max_thinking_tokens();
    for (const auto& token_id : config_proto->begin_think_token_ids()) {
        generate_config->begin_think_token_ids.push_back(token_id);
    }
    for (const auto& token_id : config_proto->end_think_token_ids()) {
        generate_config->end_think_token_ids.push_back(token_id);
    }

    for (const auto& role_addr : config_proto->role_addrs()) {
        generate_config->role_addrs.emplace_back(
            transRoleAddrType(role_addr), role_addr.ip(), role_addr.http_port(), role_addr.grpc_port());
    }

    generate_config->reuse_cache         = config_proto->reuse_cache();
    generate_config->enable_device_cache = config_proto->enable_device_cache();
    generate_config->enable_memory_cache = config_proto->enable_memory_cache();
    generate_config->enable_remote_cache = config_proto->enable_remote_cache();
    generate_config->enable_disk_cache   = config_proto->enable_disk_cache();
    generate_config->unique_key          = config_proto->unique_key();
    TRANS_OPTIONAL(trace_id);
    TRANS_OPTIONAL(group_timeout);

    // 生成式推荐：组合 token 约束
    generate_config->combo_token_size              = config_proto->combo_token_size();
    generate_config->enable_cross_sequence_ban     = config_proto->enable_cross_sequence_ban();
    generate_config->cross_seq_diverge_start_combo = config_proto->cross_seq_diverge_start_combo();
    for (const auto& combo_proto : config_proto->banned_combo_token_ids().rows()) {
        std::vector<int> combo;
        combo.reserve(combo_proto.values_size());
        for (const int value : combo_proto.values()) {
            combo.push_back(value);
        }
        generate_config->banned_combo_token_ids.push_back(std::move(combo));
    }

    generate_config->validatePrefillOnly();
    generate_config->validateLogprobs();
    return generate_config;
}

RequestInfo QueryConverter::transRequestInfo(const RequestInfoPB& request_info_pb) {
    RequestInfo request_info;
    request_info.frontend_ip = request_info_pb.frontend_ip();
    request_info.dash_ip     = request_info_pb.dash_ip();
    request_info.trace_id    = request_info_pb.trace_id();
    request_info.request_id  = request_info_pb.request_id();
    request_info.source_role = request_info_pb.source_role();
    return request_info;
}

std::shared_ptr<GenerateInput> QueryConverter::transQuery(const GenerateInputPB* input) {
    std::shared_ptr<GenerateInput> generate_input = std::make_shared<GenerateInput>();
    generate_input->request_id                    = input->request_id();
    generate_input->request_info                  = transRequestInfo(input->request_info());
    generate_input->global_start_time_us          = input->start_time();
    generate_input->begin_time_us                 = autil::TimeUtility::currentTimeInMicroSeconds();
    if (input->has_generate_config()) {
        generate_input->generate_config = transGenerateConfig(&(input->generate_config()));
    }
    if (generate_input->request_info.trace_id.empty() && generate_input->generate_config) {
        generate_input->request_info.trace_id = generate_input->generate_config->trace_id;
    }
    if (generate_input->request_info.request_id.empty()) {
        generate_input->request_info.request_id = std::to_string(input->request_id());
    }
    if (generate_input->generate_config && generate_input->generate_config->trace_id.empty()) {
        generate_input->generate_config->trace_id = generate_input->request_info.trace_id;
    }
    generate_input->input_ids = QueryConverter::decodeTokenIds(input->token_ids(), input->token_ids_bytes());
    if (input->has_v41_inputs()) {
        const auto& typed = input->v41_inputs();
        if (typed.schema_version() != 1) {
            throw std::invalid_argument("unsupported V4.1 input schema version: "
                                        + std::to_string(typed.schema_version()));
        }
        auto prepared         = std::make_shared<V41RequestInputs>();
        prepared->token_types = torch::from_blob(const_cast<int32_t*>(typed.token_types().data()),
                                                 {typed.token_types_size()},
                                                 torch::kInt32)
                                    .clone();
        prepared->image_mask = torch::empty({typed.image_mask_size()}, torch::kBool);
        for (int index = 0; index < typed.image_mask_size(); ++index) {
            prepared->image_mask.data_ptr<bool>()[index] = typed.image_mask(index);
        }
        for (const auto& source : typed.images()) {
            V41ImageInput image;
            image.start   = source.start();
            image.n_vit_h = source.n_vit_h();
            image.n_vit_w = source.n_vit_w();
            image.patches = transTensor(source.patches());
            image.types =
                torch::from_blob(const_cast<int32_t*>(source.types().data()), {source.types_size()}, torch::kInt32)
                    .clone();
            image.content_sha256     = source.content_sha256();
            image.processor_identity = source.processor_identity();
            prepared->images.push_back(std::move(image));
        }
        generate_input->v41_inputs        = std::move(prepared);
        generate_input->multimodal_inputs = std::vector<MultimodalInput>{};
    }
    if (input->multimodal_inputs_size() > 0) {
        std::vector<MultimodalInput> mm_inputs;
        for (int i = 0; i < input->multimodal_inputs_size(); i++) {
            auto               mm_input             = &input->multimodal_inputs(i);
            auto               mm_preprocess_config = &mm_input->mm_preprocess_config();
            std::vector<float> crop_positions;
            for (const auto& crop_position : mm_preprocess_config->crop_positions()) {
                crop_positions.push_back(crop_position);
            }
            mm_inputs.emplace_back(
                mm_input->multimodal_url(),
                torch::empty({0}),
                mm_input->multimodal_type(),
                mm_preprocess_config->width(),
                mm_preprocess_config->height(),
                mm_preprocess_config->min_pixels(),
                mm_preprocess_config->max_pixels(),
                mm_preprocess_config->fps(),
                mm_preprocess_config->min_frames(),
                mm_preprocess_config->max_frames(),
                crop_positions,
                mm_preprocess_config->mm_timeout_ms(),
                mm_preprocess_config->max_long_side_pixel() > 0 ? mm_preprocess_config->max_long_side_pixel() : -1);
        }
        generate_input->multimodal_inputs = std::move(mm_inputs);
    }
    if (input->has_multimodal_token_layout()) {
        MultimodalTokenLayout layout;
        for (const auto& span : input->multimodal_token_layout().spans()) {
            layout.spans.emplace_back(span.offset(), span.length());
        }
        generate_input->multimodal_token_layout = std::move(layout);
    }
    generate_input->group_size = input->group_size() > 0 ? input->group_size() : 1;
    if (input->has_group_id()) {
        generate_input->group_id = input->group_id().value();
    }
    if (input->has_request_info()) {
        const auto& info_pb                      = input->request_info();
        generate_input->request_info.frontend_ip = info_pb.frontend_ip();
        generate_input->request_info.dash_ip     = info_pb.dash_ip();
        generate_input->request_info.trace_id    = info_pb.trace_id();
        generate_input->request_info.request_id  = info_pb.request_id();
        generate_input->request_info.source_role = info_pb.source_role();
    }
    if (generate_input->request_info.trace_id.empty() && generate_input->generate_config) {
        generate_input->request_info.trace_id = generate_input->generate_config->trace_id;
    }
    if (generate_input->request_info.request_id.empty()) {
        generate_input->request_info.request_id = std::to_string(input->request_id());
    }
    if (generate_input->generate_config && generate_input->generate_config->trace_id.empty()) {
        generate_input->generate_config->trace_id = generate_input->request_info.trace_id;
    }
    // Auto-TPM QoS priority (task40): 0 = not set; TPS metrics tagging only.
    generate_input->priority = input->priority();

    return generate_input;
}

std::vector<RoleAddr> QueryConverter::getRoleAddrs(const GenerateConfigPB* config_proto) {
    std::vector<RoleAddr> role_addrs;
    for (const auto& role_addr : config_proto->role_addrs()) {
        role_addrs.emplace_back(
            transRoleAddrType(role_addr), role_addr.ip(), role_addr.http_port(), role_addr.grpc_port());
    }
    return role_addrs;
}

torch::Tensor QueryConverter::transTensor(const TensorPB& tensor_pb) {
    return TensorPbConvert::pbToTorch(tensor_pb);
}

torch::Tensor QueryConverter::decodeTokenIds(const ::google::protobuf::RepeatedField<int32_t>& token_ids,
                                             const std::string&                                token_ids_bytes) {
    if (!token_ids_bytes.empty()) {
        if (token_ids_bytes.size() % sizeof(int32_t) != 0) {
            throw std::invalid_argument("token_ids_bytes size must be a multiple of 4 bytes, got "
                                        + std::to_string(token_ids_bytes.size()));
        }
        const size_t num_tokens = token_ids_bytes.size() / sizeof(int32_t);
        if (num_tokens > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
            throw std::invalid_argument("token_ids_bytes exceeds max int64 length");
        }
        torch::Tensor result = torch::empty({static_cast<int64_t>(num_tokens)}, torch::kInt32);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        std::memcpy(result.data_ptr<int32_t>(), token_ids_bytes.data(), token_ids_bytes.size());
#else
        const auto* src = reinterpret_cast<const uint8_t*>(token_ids_bytes.data());
        auto*       dst = result.data_ptr<int32_t>();
        for (size_t i = 0; i < num_tokens; ++i) {
            const size_t   off = i * sizeof(int32_t);
            const uint32_t u   = static_cast<uint32_t>(src[off]) | (static_cast<uint32_t>(src[off + 1]) << 8)
                               | (static_cast<uint32_t>(src[off + 2]) << 16)
                               | (static_cast<uint32_t>(src[off + 3]) << 24);
            dst[i] = static_cast<int32_t>(u);
        }
#endif
        return result;
    }
    if (token_ids.empty()) {
        return torch::empty({0}, torch::kInt32);
    }
    return torch::from_blob(const_cast<int*>(token_ids.data()), {static_cast<int64_t>(token_ids.size())}, torch::kInt32)
        .clone();
}

void QueryConverter::encodeTokenIds(const int32_t*                              data,
                                    size_t                                      num_tokens,
                                    ::google::protobuf::RepeatedField<int32_t>* token_ids,
                                    std::string*                                token_ids_bytes,
                                    size_t                                      binary_threshold) {
    if (token_ids != nullptr) {
        token_ids->Clear();
    }
    if (token_ids_bytes != nullptr) {
        token_ids_bytes->clear();
    }
    if (num_tokens == 0 || data == nullptr) {
        return;
    }
    if (token_ids_bytes != nullptr && num_tokens >= binary_threshold) {
        const size_t total_bytes = num_tokens * sizeof(int32_t);
        token_ids_bytes->resize(total_bytes);
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
        std::memcpy(token_ids_bytes->data(), data, total_bytes);
#else
        auto* dst = reinterpret_cast<uint8_t*>(token_ids_bytes->data());
        for (size_t i = 0; i < num_tokens; ++i) {
            const uint32_t u   = static_cast<uint32_t>(data[i]);
            const size_t   off = i * sizeof(int32_t);
            dst[off]           = static_cast<uint8_t>(u & 0xFF);
            dst[off + 1]       = static_cast<uint8_t>((u >> 8) & 0xFF);
            dst[off + 2]       = static_cast<uint8_t>((u >> 16) & 0xFF);
            dst[off + 3]       = static_cast<uint8_t>((u >> 24) & 0xFF);
        }
#endif
        return;
    }
    if (token_ids != nullptr) {
        token_ids->Reserve(static_cast<int>(num_tokens));
        for (size_t i = 0; i < num_tokens; ++i) {
            token_ids->Add(data[i]);
        }
    }
}

void QueryConverter::transTensorPB(TensorPB* tensor_pb, const torch::Tensor& tensor) {
    TensorPbConvert::torchToPb(tensor_pb, tensor);
}

template<typename T>
void QueryConverter::mergeAndPadTensorsToTensorPB(TensorPB*                         target_pb,
                                                  const std::vector<torch::Tensor>& tensors,
                                                  T                                 pad_value) {
    if (tensors.empty()) {
        return;
    }

    int64_t max_len = 0;
    for (const auto& t : tensors) {
        RTP_LLM_CHECK(t.dim() == 2 && t.size(0) == 1);
        if (t.size(1) > max_len) {
            max_len = t.size(1);
        }
    }

    const int64_t batch_size = tensors.size();
    // Create padded tensor [batch_size, 1, max_len]
    auto merged = torch::full({batch_size, 1, max_len}, pad_value, tensors[0].options());
    for (int64_t i = 0; i < batch_size; ++i) {
        int64_t src_len = tensors[i].size(1);
        merged[i][0].slice(0, 0, src_len).copy_(tensors[i][0].slice(0, 0, src_len));
    }
    transTensorPB(target_pb, merged.contiguous());
}

template<typename Container, typename Accessor>
void QueryConverter::stackBuffersToTensorPB(TensorPB*        target_pb,
                                            const Container& source_container,
                                            Accessor         tensor_accessor) {
    torch::Tensor ref_tensor;
    for (const auto& item : source_container) {
        auto tensor_opt = std::invoke(tensor_accessor, item);
        if (tensor_opt.has_value()) {
            ref_tensor = *tensor_opt;
            break;
        }
    }

    if (!ref_tensor.defined()) {
        return;
    }

    std::vector<torch::Tensor> tensors;
    tensors.reserve(source_container.size());
    for (const auto& item : source_container) {
        auto tensor_opt = std::invoke(tensor_accessor, item);
        RTP_LLM_CHECK_WITH_INFO(tensor_opt.has_value(), "Inconsistent tensor presence in a batch for stacking.");
        tensors.push_back(tensor_opt->contiguous());
    }

    auto stacked = torch::stack(tensors, 0);
    QueryConverter::transTensorPB(target_pb, stacked);
}

namespace {

// Keep common aux fields identical between legacy and compact terminal results.
void fillAuxMetadata(AuxInfoPB* aux_info, const AuxInfo& info, const std::string& aux_string) {
    aux_info->set_cost_time_us(info.cost_time_us);
    aux_info->set_first_token_cost_time_us(info.first_token_cost_time_us);
    aux_info->set_wait_time_us(info.wait_time_us);
    aux_info->set_iter_count(info.iter_count);
    aux_info->set_input_len(info.input_len);
    aux_info->set_prefix_len(info.prefix_len);
    aux_info->set_output_len(info.output_len);
    aux_info->set_step_output_len(info.step_output_len);
    aux_info->set_pd_sep(info.pd_sep);
    aux_info->set_total_reuse_len(info.reuse_len);
    aux_info->set_local_reuse_len(info.local_reuse_len);
    aux_info->set_remote_reuse_len(info.remote_reuse_len);
    aux_info->set_memory_reuse_len(info.memory_reuse_len);
    aux_info->set_disk_reuse_len(info.disk_reuse_len);
    aux_info->set_prefill_total_reuse_len(info.prefill_total_reuse_len);
    aux_info->set_prefill_local_reuse_len(info.prefill_local_reuse_len);
    aux_info->set_prefill_remote_reuse_len(info.prefill_remote_reuse_len);
    aux_info->set_prefill_memory_reuse_len(info.prefill_memory_reuse_len);
    aux_info->set_prefill_disk_reuse_len(info.prefill_disk_reuse_len);
    aux_info->set_decode_total_reuse_len(info.decode_total_reuse_len);
    aux_info->set_decode_local_reuse_len(info.decode_local_reuse_len);
    aux_info->set_decode_remote_reuse_len(info.decode_remote_reuse_len);
    aux_info->set_decode_memory_reuse_len(info.decode_memory_reuse_len);
    aux_info->set_decode_disk_reuse_len(info.decode_disk_reuse_len);
    aux_info->set_speculative_draft_rounds(info.speculative_draft_rounds);
    for (const auto accepted_tokens : info.speculative_accepted_tokens_per_pos) {
        aux_info->add_speculative_accepted_tokens_per_pos(accepted_tokens);
    }
    aux_info->set_generation_prefill_cuda_graph_status(info.generation_prefill_cuda_graph_status);
    aux_info->set_aux_string(aux_string);
    auto* mm_map = aux_info->mutable_multimodal_lengths();
    for (const auto& [key, value] : info.multimodal_lengths) {
        (*mm_map)[key] = value;
    }
}

void transBatchedTerminal(GenerateOutputsPB*     outputs,
                          const GenerateOutputs& responses,
                          bool                   dump_aux_info,
                          const std::string&     aux_string) {
    const auto& batch = *responses.batched_output;
    const auto  beams = batch.output_ids.size(0);
    RTP_LLM_PROFILE_SCOPE_DYNAMIC("rpc.pack_terminal_result(id=%ld,beams=%ld)", responses.request_id, beams);
    RTP_LLM_CHECK(beams > 0 && batch.output_ids.device().is_cpu() && batch.output_ids.is_contiguous()
                  && batch.output_ids.dim() == 3 && batch.output_ids.size(1) == 1);
    auto* flatten = outputs->mutable_flatten_output();
    flatten->mutable_finished()->Reserve(beams);
    if (dump_aux_info) {
        flatten->mutable_aux_info()->Reserve(beams);
    }
    AuxInfoPB   common_aux;
    const char* scores      = nullptr;
    size_t      score_bytes = 0;
    if (dump_aux_info) {
        fillAuxMetadata(&common_aux, batch.aux_info, aux_string);
        if (batch.cum_log_probs.defined()) {
            const auto& tensor = batch.cum_log_probs;
            RTP_LLM_CHECK(tensor.device().is_cpu() && tensor.is_contiguous() && tensor.scalar_type() == torch::kFloat32
                          && tensor.size(0) == beams);
            auto* pb = common_aux.mutable_cum_log_probs();
            pb->set_data_type(TensorPB::FP32);
            pb->add_shape(1);  // Preserve narrow(0, beam, 1), including trailing dimensions.
            for (int dim = 1; dim < tensor.dim(); ++dim) {
                pb->add_shape(tensor.size(dim));
            }
            scores      = static_cast<const char*>(tensor.data_ptr());
            score_bytes = tensor.nbytes() / beams;
        }
    }
    for (int64_t i = 0; i < beams; ++i) {
        flatten->add_finished(true);
        if (dump_aux_info) {
            auto* aux = flatten->add_aux_info();
            aux->CopyFrom(common_aux);
            if (scores) {
                aux->mutable_cum_log_probs()->set_fp32_data(scores + i * score_bytes, score_bytes);
            }
        }
    }
    // A single bulk write replaces 1024 small tensor constructions and a second
    // merge/pad pass. No stream fields or KV ownership are used here.
    QueryConverter::transTensorPB(flatten->mutable_output_ids(), batch.output_ids);
    // Preserve legacy message presence for unsupported/absent optional tensors.
    flatten->mutable_all_probs();
    flatten->mutable_hidden_states();
    flatten->mutable_all_hidden_states();
    flatten->mutable_loss();
    flatten->mutable_logits();
}

}  // namespace

void QueryConverter::padAndStackLogprobTensorsToTensorPB(TensorPB*                         target_pb,
                                                         const std::vector<torch::Tensor>& tensors) {
    if (tensors.empty()) {
        return;
    }

    const auto& reference = tensors.front();
    RTP_LLM_CHECK_WITH_INFO(reference.defined() && reference.dim() >= 1,
                            "logprob tensor must be defined and have a token-row dimension");

    int64_t max_rows = 0;
    for (const auto& tensor : tensors) {
        RTP_LLM_CHECK_WITH_INFO(tensor.defined() && tensor.dim() == reference.dim(),
                                "logprob tensors must have a consistent rank for padding");
        RTP_LLM_CHECK_WITH_INFO(tensor.scalar_type() == reference.scalar_type()
                                    && tensor.device() == reference.device(),
                                "logprob tensors must have a consistent dtype and device for padding");
        for (int64_t dim = 1; dim < reference.dim(); ++dim) {
            RTP_LLM_CHECK_WITH_INFO(tensor.size(dim) == reference.size(dim),
                                    "logprob tensor trailing dimensions must match for padding");
        }
        max_rows = std::max(max_rows, tensor.size(0));
    }

    std::vector<int64_t> merged_shape;
    merged_shape.reserve(static_cast<size_t>(reference.dim()) + 1);
    merged_shape.push_back(static_cast<int64_t>(tensors.size()));
    merged_shape.push_back(max_rows);
    for (int64_t dim = 1; dim < reference.dim(); ++dim) {
        merged_shape.push_back(reference.size(dim));
    }

    auto merged = torch::zeros(merged_shape, reference.options());
    for (size_t index = 0; index < tensors.size(); ++index) {
        const int64_t rows = tensors[index].size(0);
        if (rows > 0) {
            merged[static_cast<int64_t>(index)].narrow(0, 0, rows).copy_(tensors[index]);
        }
    }
    transTensorPB(target_pb, merged.contiguous());
}

void QueryConverter::transResponse(GenerateOutputsPB*     outputs,
                                   const GenerateOutputs* responses,
                                   bool                   dump_aux_info,
                                   const std::string&     aux_string,
                                   const int32_t          eos_token_id) {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    outputs->set_request_id(responses->request_id);
    outputs->set_frontend_metric_only(responses->frontend_metric_only);
    if (responses->frontend_input_len.has_value()) {
        outputs->mutable_frontend_input_len()->set_value(responses->frontend_input_len.value());
    }
    if (responses->frontend_output_len.has_value()) {
        outputs->mutable_frontend_output_len()->set_value(responses->frontend_output_len.value());
    }
    if (responses->frontend_generate_token_num.has_value()) {
        outputs->mutable_frontend_generate_token_num()->set_value(responses->frontend_generate_token_num.value());
    }
    if (responses->frontend_context_token_num.has_value()) {
        outputs->mutable_frontend_context_token_num()->set_value(responses->frontend_context_token_num.value());
    }
    if (responses->frontend_context_token_num_with_cache.has_value()) {
        outputs->mutable_frontend_context_token_num_with_cache()->set_value(
            responses->frontend_context_token_num_with_cache.value());
    }
    if (responses->frontend_context_execute_time_us.has_value()) {
        outputs->mutable_frontend_context_execute_time_us()->set_value(
            responses->frontend_context_execute_time_us.value());
    }
    if (responses->frontend_context_execute_time_with_cache_us.has_value()) {
        outputs->mutable_frontend_context_execute_time_with_cache_us()->set_value(
            responses->frontend_context_execute_time_with_cache_us.value());
    }
    if (responses->frontend_generate_execute_time_us.has_value()) {
        outputs->mutable_frontend_generate_execute_time_us()->set_value(
            responses->frontend_generate_execute_time_us.value());
    }
    if (responses->frontend_speculative_verify_rounds.has_value()) {
        outputs->mutable_frontend_speculative_verify_rounds()->set_value(
            responses->frontend_speculative_verify_rounds.value());
    }
    if (responses->frontend_speculative_accepted_token_num.has_value()) {
        outputs->mutable_frontend_speculative_accepted_token_num()->set_value(
            responses->frontend_speculative_accepted_token_num.value());
    }
    if (responses->frontend_speculative_proposed_draft_tokens.has_value()) {
        outputs->mutable_frontend_speculative_proposed_draft_tokens()->set_value(
            responses->frontend_speculative_proposed_draft_tokens.value());
    }
    for (const auto& sample : responses->frontend_sp_tpot_samples) {
        auto* value = outputs->add_frontend_sp_tpot_samples();
        value->set_sequence_id(sample.first);
        value->set_tpot_us(sample.second);
    }
    if (responses->batched_output) {
        transBatchedTerminal(outputs, *responses, dump_aux_info, aux_string);
        return;
    }
    const auto& source_outputs = responses->generate_outputs;
    if (source_outputs.empty()) {
        return;
    }
    FlattenOutputPB* flatten_output = outputs->mutable_flatten_output();
    for (const auto& response : source_outputs) {
        flatten_output->add_finished(response.finished);
        if (dump_aux_info) {
            auto* aux_info = flatten_output->add_aux_info();
            fillAuxMetadata(aux_info, response.aux_info, aux_string);
            if (response.aux_info.cum_log_probs.has_value()) {
                transTensorPB(aux_info->mutable_cum_log_probs(), response.aux_info.cum_log_probs.value());
            }
            if (response.aux_info.softmax_probs.has_value()) {
                transTensorPB(aux_info->mutable_softmax_probs(), response.aux_info.softmax_probs.value());
            }
        }
    }

    {
        std::vector<torch::Tensor> output_id_tensors;
        output_id_tensors.reserve(source_outputs.size());
        for (const auto& resp : source_outputs) {
            if (resp.output_ids.defined()) {
                output_id_tensors.push_back(resp.output_ids.contiguous());
            }
        }
        if (!output_id_tensors.empty()) {
            mergeAndPadTensorsToTensorPB<int32_t>(
                flatten_output->mutable_output_ids(), output_id_tensors, eos_token_id);
        }
    }

    stackBuffersToTensorPB(
        flatten_output->mutable_all_probs(), source_outputs, [](const auto& r) { return r.aux_info.all_probs; });
    stackBuffersToTensorPB(
        flatten_output->mutable_hidden_states(), source_outputs, [](const auto& r) { return r.hidden_states; });

    stackBuffersToTensorPB(flatten_output->mutable_loss(), source_outputs, [](const auto& r) { return r.loss; });

    stackBuffersToTensorPB(flatten_output->mutable_logits(), source_outputs, [](const auto& r) { return r.logits; });

    stackBuffersToTensorPB(
        flatten_output->mutable_all_hidden_states(), source_outputs, [](const auto& r) { return r.all_hidden_states; });

    if (!source_outputs.empty() && source_outputs[0].prompt_logits.has_value()) {
        auto*       pb = flatten_output->mutable_prompt_logits();
        const auto& pl = source_outputs[0].prompt_logits.value();
        transTensorPB(pb->mutable_topk_logprobs(), pl.topk_logprobs);
        transTensorPB(pb->mutable_topk_token_ids(), pl.topk_token_ids);
        if (pl.target_logprobs.defined()) {
            transTensorPB(pb->mutable_target_logprobs(), pl.target_logprobs);
        }
        pb->set_start_pos(pl.start_pos);
        pb->set_end_pos(pl.end_pos);
    }

    if (std::any_of(
            source_outputs.begin(), source_outputs.end(), [](const auto& r) { return r.custom_output.has_value(); })) {
        stackBuffersToTensorPB(
            flatten_output->mutable_custom_output(), source_outputs, [](const auto& r) { return r.custom_output; });
    }

    // Logprob outputs are optional and absent for the common disabled path.
    // When enabled, placement metadata is emitted for every output. Compact
    // row counts may differ, so zero-count outputs get a zero-width tensor and
    // transport padding is removed by the RPC client using logprobs_counts.
    std::vector<torch::Tensor> token_logprobs;
    std::vector<torch::Tensor> top_logprob_token_ids;
    std::vector<torch::Tensor> top_logprobs;

    bool          logprobs_enabled = false;
    torch::Tensor token_reference;
    torch::Tensor top_token_reference;
    torch::Tensor top_logprobs_reference;
    for (const auto& response : source_outputs) {
        const bool has_token_logprobs = response.token_logprobs.has_value() && response.token_logprobs->defined();
        const bool has_top_token_ids =
            response.top_logprob_token_ids.has_value() && response.top_logprob_token_ids->defined();
        const bool has_top_logprobs = response.top_logprobs.has_value() && response.top_logprobs->defined();
        RTP_LLM_CHECK_WITH_INFO(has_token_logprobs == has_top_token_ids && has_token_logprobs == has_top_logprobs,
                                "Logprob tensors must be present or absent together.");
        logprobs_enabled =
            logprobs_enabled || has_token_logprobs || response.logprobs_offset != 0 || response.logprobs_count != 0;
        if (has_token_logprobs && !token_reference.defined()) {
            token_reference        = *response.token_logprobs;
            top_token_reference    = *response.top_logprob_token_ids;
            top_logprobs_reference = *response.top_logprobs;
        }
    }

    if (logprobs_enabled) {
        token_logprobs.reserve(source_outputs.size());
        top_logprob_token_ids.reserve(source_outputs.size());
        top_logprobs.reserve(source_outputs.size());
    }
    for (const auto& response : source_outputs) {
        if (!logprobs_enabled) {
            break;
        }

        const bool has_tensors = response.token_logprobs.has_value() && response.token_logprobs->defined();
        int64_t    offset      = response.logprobs_offset;
        int64_t    count       = response.logprobs_count;

        // Compatibility for callers constructed before placement metadata was
        // introduced: an aligned non-empty tensor still means offset=0.
        if (has_tensors && offset == 0 && count == 0 && response.token_logprobs->size(0) > 0) {
            count = response.token_logprobs->size(0);
        }
        RTP_LLM_CHECK_WITH_INFO(offset >= 0 && count >= 0, "logprobs offset/count must be non-negative");
        if (response.output_ids.defined()) {
            const int64_t output_token_count = response.output_ids.numel();
            RTP_LLM_CHECK_WITH_INFO(offset + count == output_token_count,
                                    "compact logprobs must cover one suffix of output_ids");
        }
        flatten_output->add_logprobs_offsets(static_cast<int32_t>(offset));
        flatten_output->add_logprobs_counts(static_cast<int32_t>(count));

        if (!has_tensors) {
            RTP_LLM_CHECK_WITH_INFO(count == 0, "positive logprobs_count requires compact tensors");
            if (token_reference.defined()) {
                token_logprobs.push_back(torch::empty({0}, token_reference.options()));
                top_logprob_token_ids.push_back(
                    torch::empty({0, top_token_reference.size(1)}, top_token_reference.options()));
                top_logprobs.push_back(
                    torch::empty({0, top_logprobs_reference.size(1)}, top_logprobs_reference.options()));
            }
            continue;
        }

        RTP_LLM_CHECK(response.token_logprobs->dim() == 1);
        RTP_LLM_CHECK(response.top_logprob_token_ids->dim() == 2);
        RTP_LLM_CHECK(response.top_logprobs->dim() == 2);
        RTP_LLM_CHECK(response.top_logprob_token_ids->size(0) == response.token_logprobs->size(0));
        RTP_LLM_CHECK(response.top_logprobs->sizes() == response.top_logprob_token_ids->sizes());

        RTP_LLM_CHECK_WITH_INFO(count == response.token_logprobs->size(0),
                                "logprobs_count must equal the compact tensor row count");
        token_logprobs.push_back(response.token_logprobs->contiguous());
        top_logprob_token_ids.push_back(response.top_logprob_token_ids->contiguous());
        top_logprobs.push_back(response.top_logprobs->contiguous());
    }

    auto serialize_optional_tensors =
        [&](const std::vector<torch::Tensor>& tensors, auto mutable_tensor_pb, const char* field_name) {
            if (tensors.empty()) {
                return;
            }
            RTP_LLM_CHECK_WITH_INFO(tensors.size() == source_outputs.size(),
                                    "Inconsistent %s tensor presence in a batch for stacking.",
                                    field_name);
            padAndStackLogprobTensorsToTensorPB(mutable_tensor_pb(), tensors);
        };
    serialize_optional_tensors(
        token_logprobs, [&]() { return flatten_output->mutable_token_logprobs(); }, "token_logprobs");
    serialize_optional_tensors(
        top_logprob_token_ids,
        [&]() { return flatten_output->mutable_top_logprob_token_ids(); },
        "top_logprob_token_ids");
    serialize_optional_tensors(top_logprobs, [&]() { return flatten_output->mutable_top_logprobs(); }, "top_logprobs");

    RTP_LLM_LOG_DEBUG("transResponse done");
}

}  // namespace rtp_llm
