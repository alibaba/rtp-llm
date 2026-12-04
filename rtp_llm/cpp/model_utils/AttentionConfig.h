#pragma once

#include "rtp_llm/cpp/model_utils/RopeConfig.h"
#include <c10/core/ScalarType.h>
#include <vector>

namespace rtp_llm {

enum class KvCacheDataType : int8_t {
    BASE  = 0,
    INT8  = 1,
    FP8   = 2,
    NVFP4 = 3
};

enum class IndexerKvCacheFormat : int8_t {
    FP8   = 0,
    MXFP8 = 1
};

// Packed single-level block-16 NVFP4 sparse MLA KV row byte widths shared across C++ and Python
// (288B kv_c = 256B FP4 + 32B E4M3 scales, 36B k_pe = 32B FP4 + 4B E4M3 scales, 12B align pad -> 336B).
constexpr size_t kNvfp4MlaNopeBytes = 256 + 32;
constexpr size_t kNvfp4MlaRowBytes  = 336;

std::string kvCacheDataTypeToString(KvCacheDataType kv_cache_dtype);
std::string indexerKvCacheFormatToString(IndexerKvCacheFormat format);

KvCacheDataType inline loadKvCacheDataTypeFromString(const std::string& str) {
    if (str == "base" || str == "fp16") {
        return KvCacheDataType::BASE;
    } else if (str == "int8") {
        return KvCacheDataType::INT8;
    } else if (str == "fp8") {
        return KvCacheDataType::FP8;
    } else if (str == "nvfp4") {
        return KvCacheDataType::NVFP4;
    } else {
        return KvCacheDataType::BASE;
    }
}

struct AttentionConfigs {
    size_t head_num;
    size_t kv_head_num;
    size_t size_per_head;

    // rotary embending config
    RopeConfig rope_config;

    // kv cache block
    size_t tokens_per_block        = 8;
    size_t kernel_tokens_per_block = 0;

    float q_scaling         = 1.0f;
    bool  fuse_qkv_add_bias = true;
    bool  use_logn_attn     = false;
    bool  is_causal         = true;

    // mla config
    bool   use_mla = false;
    size_t q_lora_rank;
    size_t kv_lora_rank;
    size_t nope_head_dim;
    size_t rope_head_dim;
    size_t v_head_dim;

    // softmax config
    float           softmax_extra_scale = 1.0f;
    KvCacheDataType kv_cache_dtype      = KvCacheDataType::BASE;
    bool            need_rope_kv_cache  = true;

    // sparse attention config
    bool                 is_sparse               = false;
    int                  indexer_head_dim        = 0;
    int                  indexer_head_num        = 0;
    int                  indexer_topk            = 0;
    IndexerKvCacheFormat indexer_kv_cache_format = IndexerKvCacheFormat::FP8;

    // DeepSeek-V4 specific
    // Per-layer attention type schedule. Length == num_layers (+1 for MTP).
    //   value 0   -> sliding-window-only / non-compressed (Flash first 2 layers, MTP last)
    //   value 4   -> CSA (compress every m=4 raw tokens, with lightning indexer + top-k)
    //   value 128 -> HCA (compress every m'=128 raw tokens, dense MQA)
    std::vector<int> layer_compress_ratios;
    // Output projection: grouped (n_h heads -> g groups -> per-group rank -> hidden_size)
    size_t o_groups               = 0;
    size_t o_lora_rank            = 0;
    // Sliding-window bypass attention window size (0 disables SWA bypass)
    int    sliding_window         = 0;
    // Separate RoPE base for the compressed K branch (V4: rope_theta=10000 main, compress=160000)
    double compress_rope_theta    = 0.0;

    // data type for attention computation
    c10::ScalarType dtype = c10::ScalarType::Half;

    // maximum sequence length for RoPE cache generation
    size_t max_seq_len = 32768;

    // speculative decoding: tokens generated per cycle (0 = no speculative decoding)
    int64_t gen_num_per_cycle = 0;

public:
    std::string DebugAttentionConfigStr() const;
};

}  // namespace rtp_llm
