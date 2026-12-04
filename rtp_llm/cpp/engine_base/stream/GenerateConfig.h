#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rtp_llm/cpp/utils/StringUtil.h"
#include "autil/legacy/jsonizable.h"
#include "rtp_llm/cpp/config/RoleTypes.h"
#include "rtp_llm/cpp/config/SpecialTokens.h"

namespace rtp_llm {

// NOTE: The params in generate config should be splitted into two parts:
//       1. The params that can be different for a single sampler.
//       e.g. top_k, top_p, temperature, repetition_penalty, etc.
//       2. The params that must be the same for a single sampler.
//       e.g. beam_size, max_seq_len, etc.
//       For the second part, different samplers should be created for different params.
//       So they can not be batched together for now.

enum class ReturnAllProbsMode {
    NONE     = 0,
    DEFAULT  = 1,
    ORIGINAL = 2
};

enum class ThinkingMode {
    UNSPECIFIED = 0,
    DISABLED    = 1,
    ADAPTIVE    = 2,
    ENABLED     = 3,
};

inline ThinkingMode normalizeThinkingMode(int value) {
    if (value < static_cast<int>(ThinkingMode::UNSPECIFIED) || value > static_cast<int>(ThinkingMode::ENABLED)) {
        return ThinkingMode::UNSPECIFIED;
    }
    return static_cast<ThinkingMode>(value);
}

class GenerateConfig: public autil::legacy::Jsonizable {
public:
    int global_request_id  = -1;
    int max_new_tokens     = 8192;
    int min_new_tokens     = 0;
    int num_validate_token = 0;  // for speculative decoding validation.

    int                        num_beams = 1;
    std::vector<int>           variable_num_beams;
    int                        num_return_sequences = 1;
    int                        top_k                = 0;
    float                      top_p                = 1.0;
    float                      temperature          = 1.0;
    float                      repetition_penalty   = 1.0;
    float                      presence_penalty     = 0.0;
    float                      frequency_penalty    = 0.0;
    std::optional<int>         no_repeat_ngram_size;
    std::optional<int>         random_seed;
    std::optional<float>       top_p_decay;
    std::optional<float>       top_p_min;
    std::optional<int>         top_p_reset_ids;
    std::optional<std::string> task_id;
    std::optional<std::string> json_schema;
    std::optional<std::string> regex;
    std::optional<std::string> ebnf;
    std::optional<std::string> structural_tag;
    // Legacy raw-request compatibility only. Matcher behavior is controlled by GrammarConfig.
    bool                     grammar_terminate_without_stop_token = false;
    std::string              adapter_name                         = "";
    std::vector<std::string> adapter_names;

    std::vector<int>              select_tokens_id;
    std::vector<std::string>      select_tokens_str;
    int                           calculate_loss        = 0;
    int                           hidden_states_cut_dim = 0;
    bool                          return_logits         = false;
    std::optional<int>            logits_index;
    bool                          return_prompt_logits      = false;
    int                           prompt_logits_top_k       = 64;
    int                           prompt_logits_start       = -1;
    int                           prompt_logits_end         = -1;
    bool                          return_target_logprob     = true;
    bool                          return_cum_log_probs      = false;
    bool                          return_incremental        = false;
    bool                          return_hidden_states      = false;
    bool                          return_all_hidden_states  = false;
    // Zero-token opt-in requires capture admission; positive generation and bare zero remain best-effort.
    // Explicit prompt capture requires reuse_cache=false.
    bool                          capture_hidden_states     = false;
    bool                          normalized_hidden_states  = false;
    bool                          return_output_ids         = false;
    bool                          return_input_ids          = false;
    bool                          is_streaming              = false;
    bool                          frontend_metric_streaming = false;
    int                           timeout_ms                = -1;
    bool                          sp_edit                   = false;
    bool                          force_disable_sp_run      = false;
    bool                          force_sp_accept           = false;
    ReturnAllProbsMode            return_all_probs          = ReturnAllProbsMode::NONE;
    bool                          return_logprobs           = false;
    int                           top_logprobs              = 0;
    bool                          return_softmax_probs      = false;
    bool                          aux_info                  = true;
    std::vector<std::vector<int>> stop_words_list;
    std::vector<std::string>      stop_words_str;
    bool                          print_stop_words = false;
    std::string                   sp_advice_prompt;
    std::vector<int>              sp_advice_prompt_token_ids;

    bool do_sample             = true;
    bool can_use_pd_separation = true;
    bool pd_separation         = false;

    bool               in_think_mode       = false;
    ThinkingMode       thinking_mode       = ThinkingMode::UNSPECIFIED;
    int                max_thinking_tokens = 0;
    std::vector<int>   begin_think_token_ids;
    std::vector<int>   end_think_token_ids;
    bool               gen_timeline  = false;
    bool               profile_light = false;
    int                profile_step  = 3;
    std::string        profile_trace_name;
    bool               ignore_eos          = false;
    bool               reuse_cache         = true;
    bool               enable_device_cache = true;
    bool               enable_memory_cache = true;
    bool               enable_disk_cache   = true;
    bool               enable_remote_cache = true;
    std::optional<bool> enable_p2p_writeback;
    std::string        trace_id;
    std::optional<int> group_timeout;
    std::string        unique_key;

    // 生成式推荐：组合 token 粒度去重与曝光过滤
    // combo_token_size 表示一个商品由多少个连续 token 组成（0 表示关闭该功能）
    int combo_token_size = 0;
    // banned_combo_token_ids 是禁止生成的商品 token 组合列表，每项长度应等于 combo_token_size
    std::vector<std::vector<int>> banned_combo_token_ids;
    // 跨序列 combo 去重：当 num_return_sequences > 1 时，任一序列生成完整 combo 后
    // 自动广播到其他序列的 banned_combos，尽力降低多条序列输出重复（best-effort）。默认关闭。
    // 启用后采用主序列保护模式：序列 0 不接收其他序列的 ban，补充序列接收所有。
    // 限制：同一 decode step 内并发生成的相同 combo、以及 diverge_start 之前的 greedy
    // 一致前缀，不在去重保证范围内。
    bool enable_cross_sequence_ban = false;
    // 跨序列分叉起始商品位置：前 N 个商品所有序列保持 greedy 一致，
    // 从第 N+1 个商品开始对非主序列施加 top-K 遮蔽制造分叉。默认 0（立即分叉）。
    int cross_seq_diverge_start_combo = 0;

    bool isPrefillOnly() const {
        return max_new_tokens == 0;
    }

    bool requiresHiddenStateCaptureAdmission() const {
        return isPrefillOnly() && capture_hidden_states;
    }

    void enforcePromptScoringConstraints() {
        max_new_tokens        = 1;
        is_streaming          = false;
        reuse_cache           = false;
        can_use_pd_separation = false;
    }

    void validateLogprobs() {
        if (top_logprobs < 0 || top_logprobs > 20) {
            throw std::invalid_argument("top_logprobs must be between 0 and 20");
        }
        if (!return_logprobs && top_logprobs > 0) {
            throw std::invalid_argument("top_logprobs requires return_logprobs=true");
        }
        if (return_logprobs && (hasNumBeams() || num_return_sequences < 0 || num_return_sequences > 1)) {
            throw std::invalid_argument("compact logprobs requires single-sequence generation");
        }
        if (return_logprobs && thinking_mode == ThinkingMode::ADAPTIVE) {
            throw std::invalid_argument("compact logprobs requires a fixed thinking mode");
        }
        if (return_logprobs && isPrefillOnly()) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_logprobs");
        }
    }

    void validatePrefillOnly() {
        if (max_new_tokens < 0) {
            throw std::invalid_argument("max_new_tokens must be greater than or equal to 0, got "
                                        + std::to_string(max_new_tokens));
        }
        if (return_prompt_logits) {
            enforcePromptScoringConstraints();
        }
        if (!isPrefillOnly()) {
            return;
        }
        if (min_new_tokens > 0) {
            throw std::invalid_argument("max_new_tokens == 0 does not support min_new_tokens > 0");
        }
        if (num_beams > 1) {
            throw std::invalid_argument("max_new_tokens == 0 does not support num_beams > 1");
        }
        if (!variable_num_beams.empty()) {
            throw std::invalid_argument("max_new_tokens == 0 does not support non-empty variable_num_beams");
        }
        if (num_return_sequences > 1) {
            throw std::invalid_argument("max_new_tokens == 0 does not support num_return_sequences > 1");
        }
        if (return_logits) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_logits");
        }
        if (calculate_loss != 0) {
            throw std::invalid_argument("max_new_tokens == 0 does not support calculate_loss");
        }

        if (return_softmax_probs) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_softmax_probs");
        }
        if (return_all_probs != ReturnAllProbsMode::NONE) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_all_probs");
        }
        if (return_logprobs) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_logprobs");
        }
        if (return_cum_log_probs) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_cum_log_probs");
        }
        if (return_hidden_states) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_hidden_states");
        }
        if (return_all_hidden_states) {
            throw std::invalid_argument("max_new_tokens == 0 does not support return_all_hidden_states");
        }
    }

    bool top1() const {
        return top_k == 1;
    }

    bool stochastic() const {
        return do_sample && !top1();
    }

    std::vector<RoleAddr> role_addrs;

    int maxNumBeams() {
        if (variable_num_beams.size() > 0) {
            return *std::max_element(variable_num_beams.begin(), variable_num_beams.end());
        } else {
            return num_beams;
        }
    }

    bool hasNumBeams() {
        return maxNumBeams() > 1;
    }

    bool hasStructuredOutputRequest() const noexcept {
        // response_format envelope is projected to typed fields by Python ResponseFormatBuilder.
        return json_schema.has_value() || regex.has_value() || ebnf.has_value() || structural_tag.has_value();
    }

    void addSpecialTokens(const rtp_llm::SpecialTokens& special_tokens) {
        for (const auto& vec : special_tokens.stop_words_id_list) {
            std::vector<int> tmpVec;
            for (int64_t val : vec) {
                tmpVec.push_back(static_cast<int>(val));
            }
            stop_words_list.push_back(tmpVec);
        }
        const auto& vec = special_tokens.stop_words_str_list;
        stop_words_str.insert(stop_words_str.begin(), vec.begin(), vec.end());
    }

    std::string debugString() const {
        auto summarize_optional_string = [](const std::optional<std::string>& field) {
            return field.has_value() ? "len=" + std::to_string(field->size()) : std::string("<unset>");
        };
        auto summarize_optional_bool = [](const std::optional<bool>& field) -> const char* {
            return field.has_value() ? (*field ? "true" : "false") : "<unset>";
        };
        std::stringstream debug_string;
        debug_string << "GenerateConfig {"
                     << "max_new_tokens:" << max_new_tokens << ", min_new_tokens:" << min_new_tokens
                     << ", num_beams:" << num_beams << ", variable_num_beams:" << vectorToString(variable_num_beams)
                     << ", num_return_sequences:" << num_return_sequences << ", calculate_loss:" << calculate_loss
                     << ", return_logits:" << return_logits << ", return_incremental: " << return_incremental
                     << ", return_hidden_states:" << return_hidden_states
                     << ", return_all_hidden_states:" << return_all_hidden_states
                     << ", capture_hidden_states:" << capture_hidden_states
                     << ", hidden_states_cut_dim:" << hidden_states_cut_dim
                     << ", normalized_hidden_states:" << normalized_hidden_states
                     << ", return_output_ids:" << return_output_ids << ", return_input_ids:" << return_input_ids
                     << ", is_streaming:" << is_streaming << ", frontend_metric_streaming:" << frontend_metric_streaming
                     << ", timeout_ms:" << timeout_ms << ", top_k:" << top_k << ", top_p:" << top_p
                     << ", force_disable_sp_run: " << force_disable_sp_run << ", force_sp_accept: " << force_sp_accept
                     << ", return_all_probs: " << static_cast<int>(return_all_probs)
                     << ", json_schema: " << summarize_optional_string(json_schema)
                     << ", regex: " << summarize_optional_string(regex) << ", ebnf: " << summarize_optional_string(ebnf)
                     << ", structural_tag: " << summarize_optional_string(structural_tag)
                     << ", return_logprobs: " << return_logprobs << ", top_logprobs: " << top_logprobs
                     << ", stop_words_list:" << vectorsToString(stop_words_list)
                     << ", grammar_terminate_without_stop_token: " << grammar_terminate_without_stop_token
                     << ", can_use_pd_separation: " << can_use_pd_separation << ", pd_separation: " << pd_separation
                     << ", in_think_mode: " << in_think_mode << ", thinking_mode: " << static_cast<int>(thinking_mode)
                     << ", max_thinking_tokens: " << max_thinking_tokens
                     << ", begin_think_token_ids: " << vectorToString(begin_think_token_ids)
                     << ", end_think_token_ids: " << vectorToString(end_think_token_ids)
                     << ", gen_timeline: " << gen_timeline << ", profile_light: " << profile_light
                     << ", profile_step: " << profile_step << ", reuse_cache: " << reuse_cache
                     << ", enable_device_cache: " << enable_device_cache
                     << ", enable_memory_cache: " << enable_memory_cache << ", enable_disk_cache: " << enable_disk_cache
                     << ", enable_remote_cache: " << enable_remote_cache << ", unique_key: " << unique_key
                     << ", enable_p2p_writeback: " << summarize_optional_bool(enable_p2p_writeback)
                     << ", combo_token_size: " << combo_token_size
                     << ", banned_combo_token_ids_size: " << banned_combo_token_ids.size()
                     << ", enable_cross_sequence_ban: " << enable_cross_sequence_ban
                     << ", cross_seq_diverge_start_combo: " << cross_seq_diverge_start_combo << "}";
        return debug_string.str();
    }

    void Jsonize(autil::legacy::Jsonizable::JsonWrapper& json) override {
#define JSONIZE(field) json.Jsonize(#field, field, field)
// used for de-serialization
#define JSONIZE_OPTIONAL(field)                                                                                        \
    try {                                                                                                              \
        using Type = decltype(field)::value_type;                                                                      \
        Type field##Tmp;                                                                                               \
        json.Jsonize(#field, field##Tmp);                                                                              \
        field = field##Tmp;                                                                                            \
    } catch (autil::legacy::ExceptionBase & e) {                                                                       \
        if (field.has_value() == false) {                                                                              \
            field = std::nullopt;                                                                                      \
        }                                                                                                              \
    }
        JSONIZE(max_new_tokens);
        JSONIZE(min_new_tokens);
        JSONIZE(num_validate_token);
        JSONIZE(num_beams);
        JSONIZE(variable_num_beams);
        JSONIZE(num_return_sequences);
        JSONIZE(top_k);
        JSONIZE(top_p);
        JSONIZE(temperature);
        JSONIZE(repetition_penalty);
        JSONIZE(do_sample);
        JSONIZE_OPTIONAL(no_repeat_ngram_size);
        JSONIZE_OPTIONAL(random_seed);
        JSONIZE_OPTIONAL(top_p_decay);
        JSONIZE_OPTIONAL(top_p_min);
        JSONIZE_OPTIONAL(top_p_reset_ids);
        JSONIZE_OPTIONAL(task_id);
        JSONIZE_OPTIONAL(json_schema);
        JSONIZE_OPTIONAL(regex);
        JSONIZE_OPTIONAL(ebnf);
        JSONIZE_OPTIONAL(structural_tag);
        JSONIZE(grammar_terminate_without_stop_token);
        try {
            std::string adapter_name_;
            json.Jsonize("adapter_name", adapter_name_);
            adapter_name = adapter_name_;
        } catch (autil::legacy::ExceptionBase& e) {
            try {
                std::vector<std::string> adapter_names_;
                json.Jsonize("adapter_name", adapter_names_);
                adapter_names = adapter_names_;
            } catch (autil::legacy::ExceptionBase& e) {
                // noop
            }
        }
        JSONIZE(select_tokens_id);
        JSONIZE(select_tokens_str);
        JSONIZE(calculate_loss);
        JSONIZE(return_logits);
        JSONIZE(return_prompt_logits);
        JSONIZE(prompt_logits_top_k);
        JSONIZE(prompt_logits_start);
        JSONIZE(prompt_logits_end);
        JSONIZE(return_target_logprob);
        JSONIZE(return_incremental);
        JSONIZE(return_hidden_states);
        JSONIZE(return_all_hidden_states);
        JSONIZE(capture_hidden_states);
        JSONIZE(hidden_states_cut_dim);
        JSONIZE(normalized_hidden_states);
        JSONIZE(return_output_ids);
        JSONIZE(return_input_ids);
        JSONIZE(is_streaming);
        // Internal transport control: it is populated by QueryConverter from
        // the private model-RPC field and must never be accepted from public
        // JSON requests.
        JSONIZE(timeout_ms);
        JSONIZE(stop_words_list);
        JSONIZE(stop_words_str);
        JSONIZE(print_stop_words);
        JSONIZE(sp_edit);
        JSONIZE(force_disable_sp_run);
        JSONIZE(force_sp_accept);
        // autil JSONIZE doesn't handle enum class; round-trip through int.
        // Back-compat: old SDK clients send return_all_probs as a JSON bool. Try int
        // first (new wire format); on parse failure, fall back to bool: true→DEFAULT,
        // false→NONE. Without this fallback an old bool payload raises
        // autil::legacy::ExceptionBase and the surrounding catch nulls the entire
        // generate_config.
        int return_all_probs_int = static_cast<int>(return_all_probs);
        try {
            json.Jsonize("return_all_probs", return_all_probs_int, return_all_probs_int);
            // Validate enum range before casting — a malformed payload could send
            // an out-of-range int that would otherwise produce an undefined enum value.
            if (return_all_probs_int < static_cast<int>(ReturnAllProbsMode::NONE)
                || return_all_probs_int > static_cast<int>(ReturnAllProbsMode::ORIGINAL)) {
                return_all_probs_int = static_cast<int>(ReturnAllProbsMode::NONE);
            }
            return_all_probs = static_cast<ReturnAllProbsMode>(return_all_probs_int);
        } catch (autil::legacy::ExceptionBase& e) {
            try {
                bool return_all_probs_bool = (return_all_probs != ReturnAllProbsMode::NONE);
                json.Jsonize("return_all_probs", return_all_probs_bool, return_all_probs_bool);
                return_all_probs = return_all_probs_bool ? ReturnAllProbsMode::DEFAULT : ReturnAllProbsMode::NONE;
            } catch (autil::legacy::ExceptionBase& e2) {
                // field absent or other parse error — keep prior value
            }
        }
        JSONIZE(return_logprobs);
        JSONIZE(top_logprobs);
        JSONIZE(sp_advice_prompt);
        JSONIZE(sp_advice_prompt_token_ids);
        JSONIZE(in_think_mode);
        int thinking_mode_int = static_cast<int>(thinking_mode);
        json.Jsonize("thinking_mode", thinking_mode_int, thinking_mode_int);
        thinking_mode = normalizeThinkingMode(thinking_mode_int);
        JSONIZE(max_thinking_tokens);
        JSONIZE(begin_think_token_ids);
        JSONIZE(end_think_token_ids);
        JSONIZE(gen_timeline);
        JSONIZE(profile_light);
        JSONIZE(profile_step);
        JSONIZE(profile_trace_name);
        JSONIZE(reuse_cache);
        JSONIZE(enable_device_cache);
        JSONIZE(enable_memory_cache);
        JSONIZE(enable_disk_cache);
        JSONIZE(enable_remote_cache);
        JSONIZE_OPTIONAL(enable_p2p_writeback);
        JSONIZE(aux_info);
        JSONIZE_OPTIONAL(group_timeout);
        JSONIZE(unique_key);
        JSONIZE(combo_token_size);
        JSONIZE(banned_combo_token_ids);
        JSONIZE(enable_cross_sequence_ban);
        JSONIZE(cross_seq_diverge_start_combo);
#undef JSONIZE
#undef JSONIZE_OPTIONAL
    }
};

}  // namespace rtp_llm
