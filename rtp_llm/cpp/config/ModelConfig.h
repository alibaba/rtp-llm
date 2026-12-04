#pragma once

#include "rtp_llm/cpp/model_utils/layernorm_types.h"
#include "rtp_llm/cpp/model_utils/activation_types.h"
#include "rtp_llm/cpp/model_utils/quantization.h"
#include "rtp_llm/cpp/model_utils/RopeConfig.h"
#include "rtp_llm/cpp/model_utils/QuantInfo.h"
#include "rtp_llm/cpp/model_utils/AttentionConfig.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/config/EplbConfig.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/cpp/config/SpecialTokens.h"
#include "rtp_llm/cpp/cache/KVCacheSpecDesc.h"
#include <vector>
#include <string>
#include <map>

namespace rtp_llm {

using LayerKVCacheSpecDescs = std::vector<std::vector<KVCacheSpecDesc>>;

int64_t resolveMtpInputHiddenSize(int64_t hidden_size, int64_t hc_mult);

enum TaskType {
    DENSE_EMBEDDING    = 0,
    ALL_EMBEDDING      = 1,
    SPARSE_EMBEDDING   = 2,
    COLBERT_EMBEDDING  = 3,
    LANGUAGE_MODEL     = 4,
    SEQ_CLASSIFICATION = 5,
    RERANKER           = 6,
    LINEAR_SOFTMAX     = 7,
    BGE_M3             = 8
};

class MMModelConfig {
public:
    bool                              is_multimodal      = false;
    std::vector<std::vector<int64_t>> mm_sep_tokens      = {};
    bool                              include_sep_tokens = false;
    // Model-only ID for non-text prompt rows; raw feature hashes remain KV-cache keys.
    // Disabled for all existing models unless explicitly configured.
    int64_t semantic_mm_token_id    = -1;
    int64_t mm_padding_size         = 0;
    int64_t mm_position_ids_style   = 0;  // 0 for default; 1 for chatglm4v; 2 for qwen2 vl
    bool    hash_embedding_features = true;
};

class ModelConfig {
public:
    // model variant params used in ft
    int64_t num_layers  = 0;
    int64_t hidden_size = 0;

    // Startup-only target-prefill capture profile. An empty layer list disables capture.
    std::vector<int64_t>    hidden_state_capture_layer_ids = {};
    HiddenStateCaptureDtype hidden_state_capture_dtype     = HiddenStateCaptureDtype::BF16;
    // Positive per-owner limits, including published objects awaiting receiver deletion.
    // Defaults do not enable capture or account for temporary GPU/staging headroom.
    int64_t hidden_state_capture_max_inflight_samples = 64;
    int64_t hidden_state_capture_max_inflight_bytes   = 1073741824;  // 1 GiB payload
    int64_t hidden_state_capture_max_inflight_tokens  = 131072;
    int64_t hidden_state_capture_max_pending_batches  = 8;
    int64_t hidden_state_capture_poll_interval_ms     = 1000;  // No timeout-based refund.

    // Attention configuration - contains all attention-related params
    AttentionConfigs      attn_config;
    LinearAttentionConfig linear_attention_config;
    HybridAttentionConfig hybrid_attention_config;

    // rope config for deepseek
    double deepseek_rope_mscale    = 1.0;
    double deepseek_mscale_all_dim = 1.0;

    // deepseek moe extra params
    int64_t moe_n_group    = 1;
    int64_t moe_topk_group = 1;

    double routed_scaling_factor = 1.0;  // used in deepseek v2 and glm4 moe

    double         layernorm_eps   = 1e-5;
    LayerNormType  layernorm_type  = LayerNormType::pre_layernorm;
    NormType       norm_type       = NormType::rmsnorm;
    TaskType       task_type       = TaskType::LANGUAGE_MODEL;
    ActivationType activation_type = ActivationType::Swiglu;
    DataType       data_type       = DataType::TYPE_FP16;

    int64_t position_ids_style    = 0;
    double  partial_rotary_factor = 1.0;
    // for Gemma, hidden_states = hidden_states * (hidden_size**0.5)
    double input_embedding_scalar = 1;
    double residual_scalar        = 1;

    bool qk_norm = false;

    bool use_norm_input_residual    = false;
    bool use_norm_attn_out_residual = false;

    int64_t max_seq_len       = 0;
    int64_t gen_num_per_cycle = 0;  // speculative decoding: tokens per cycle
    int64_t vocab_size        = 0;
    // Output vocab pruning contract: empty means disabled; otherwise ids must be strictly
    // ascending and deduplicated, each in [0, vocab_size), and output_vocab_padded_size >= ids.size().
    std::vector<int64_t> output_vocab_ids;
    int64_t              output_vocab_padded_size   = 0;
    int64_t              input_vocab_size           = 0;  // 0 if not set
    int64_t              type_vocab_size            = 0;
    int64_t              embedding_size             = 0;
    int64_t              expert_num                 = 0;
    int64_t              moe_k                      = 0;
    bool                 moe_normalize_expert_scale = false;
    // 0 for no moe; 1 for all layer moe; 2 for partial layer moe
    int64_t moe_style = 0;
    // 0 for softmax; 1 for sigmoid; 2 for sqrt_softplus (DeepSeek-V4)
    int64_t              scoring_func    = 0;
    std::vector<int64_t> moe_layer_index = {};

    // Hyper-connection residual multiplier. Default 1 (no expansion).
    int64_t hc_mult = 1;
    // DeepSeek-V4 specific.
    int64_t hc_sinkhorn_iters = 0;
    double  hc_eps            = 1e-6;
    double  swiglu_limit      = 0.0;
    int64_t num_hash_layers   = 0;

    bool   has_positional_encoding    = false;
    bool   has_pre_decoder_layernorm  = false;
    bool   has_post_decoder_layernorm = true;
    bool   has_lm_head                = true;
    bool   use_attention_linear_bias  = false;
    bool   use_fp32_to_compute_logit  = false;
    bool   add_bias_linear            = false;
    bool   has_moe_norm               = false;
    double logit_scale                = 1.0;
    bool   use_kvcache                = true;

    int64_t pre_seq_len       = 0;
    bool    prefix_projection = false;

    bool reverse_e_h_norm = false;

    // Reuse DSA top-k indices within one MTP proposal cycle.

    // Model loading and quantization
    std::string   tokenizer_path = "";
    std::string   ckpt_path      = "";
    SpecialTokens special_tokens;
    QuantAlgo     quant_algo;

    // EPLB configuration
    EPLBConfig eplb_config;

    // Multimodal model configuration
    MMModelConfig mm_model_config;

    // Declarative per-model KV cache layout. C++ cache config consumes this
    // and performs runtime finalization such as block/ring sizing.
    LayerKVCacheSpecDescs kv_cache_spec_descs;
    // This model uses local Page-RR KV tables even when Query CP is disabled or the role is Decode.
    bool use_page_rr_kv_cache = false;
    // Model policy for prefix recomputation; live P/D transfers are unaffected.
    int     cache_min_replay_tokens = 1;
    int64_t cache_key_hash_seed     = 0;

    // Fields merged from PyModelConfig
    std::string extra_data_path       = "";
    std::string local_extra_data_path = "";
    std::string model_type            = "";
    std::string ptuning_path          = "";

    ModelConfig() = default;

    // Setter methods with validation (throw exception on invalid input)
    void             set_layer_norm_type(std::string layernorm_type_str);
    void             set_norm_type(std::string norm_type_str);
    void             set_task_type(std::string task);
    void             set_activation_type(std::string activation_type_str);
    void             set_data_type(std::string data_type_str);
    bool             isGatedActivation() const;
    int64_t          getMtpInputHiddenSize() const;
    AttentionConfigs getAttentionConfigs(int64_t tp_size) const;
    bool             isKvCacheQuant() const;
    std::string      to_string() const;
};

}  // namespace rtp_llm
