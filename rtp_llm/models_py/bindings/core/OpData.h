#pragma once
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/cpp/models/models_weight/Weights.h"
#include "rtp_llm/models_py/bindings/core/CommonDefines.h"
#include "rtp_llm/cpp/model_utils/activation_types.h"
#include "rtp_llm/cpp/model_utils/AttentionConfig.h"
#include "rtp_llm/cpp/models/eplb/stats/ExpertStats.h"
#include "rtp_llm/models_py/bindings/ParamsBase.h"
#include "rtp_llm/models_py/bindings/core/TensorHolder.h"
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <memory>
#include <torch/extension.h>
#include <torch/python.h>
#include <ATen/Generator.h>
#include <type_traits>

namespace rtp_llm {
struct ServingPrefix;

// Overflow-free positive 64-bit request key from unsigned (stream_uid, beam_idx).
// Uses SplitMix64 over uint64_t (zero signed UB) and masks into [1, INT64_MAX].
inline int64_t makeQsaServingRequestKey(uint64_t stream_uid, uint32_t beam_idx) {
    uint64_t z = stream_uid ^ (static_cast<uint64_t>(beam_idx) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z          = z ^ (z >> 31);
    return static_cast<int64_t>((z & 0x7FFFFFFFFFFFFFFFULL) | 1ULL);
}

enum class ParallelMode {
    TP = 0,
    DP = 1,
    /** Spans all ranks, including every PP stage. */
    WORLD  = 2,
    FFN_TP = 3,
    EP     = 4,
    EPLB   = 5,
    /** Spans all TP/DP ranks in the current PP stage; aliases WORLD when pp_size is one. */
    STAGE = 6,
    /** Spans PP stages with the same DP/TP coordinates. */
    PP = 7,
};

// A batch includes two parts: context batch and decoder batch.
// context batch is request for initial word, decoder batch is request for incremental word.
// ids and lengths are int32_t
struct GptModelInputs {
    // Input-owner-only snapshot captured while assembling this exact batch.
    // Not broadcast to TP peers and never read back from CUDA for recording.
    struct RecordedLengths {
        std::vector<int32_t> q_tokens;
        std::vector<int32_t> kv_tokens_before;
    };
    std::optional<RecordedLengths> record_lengths;
    // Present only when this batch has a serving-prefix owner. When present,
    // indices match the cache-table rows, including rows without a prefix.
    std::vector<std::shared_ptr<const ServingPrefix>> serving_prefixes;
    // Per-row persistent request identity (e.g. (stream_id + 1) * 1024 + beam)
    // used to assign stable GPU hot-KV cache slots across continuous-batching churn.
    std::vector<int64_t> serving_request_keys;
    // TP transports page identities and request keys, never rank-local mapped pointers.
    torch::Tensor serving_host_page_ids;   // CPU int64 [record, {row,set,column,block,generation}].
    torch::Tensor serving_request_key_ids; // CPU int64 [batch], 0 = no key.
    void bindServingPrefix(size_t row, const std::shared_ptr<const ServingPrefix>& prefix) {
        if (!prefix) {
            return;
        }
        const auto batch = static_cast<size_t>(input_lengths.size(0));
        if (serving_prefixes.empty()) {
            serving_prefixes.resize(batch);
        }
        serving_prefixes.at(row) = prefix;
    }
    void bindServingRequestKey(size_t row, int64_t key) {
        if (key <= 0) {
            return;
        }
        const auto batch = static_cast<size_t>(input_lengths.size(0));
        if (serving_request_keys.empty()) {
            serving_request_keys.assign(batch, 0);
        }
        serving_request_keys.at(row) = key;
    }
    int64_t                        record_execution_id = 0;
    torch::Tensor engram_token_windows;
    torch::Tensor mm_features_spans;
    // input_lengths holds original input length for requests,
    // shape [decoder_batch_size + context_batch_size], int32
    // sequence_lengths holds current sequence length for incremental decoding requests,
    // shape [decoder_batch_size], int32
    mutable torch::Tensor combo_tokens;       // [cumulated_seq_len]
    torch::Tensor         input_lengths;      // [batch_size]
    torch::Tensor         sequence_lengths;   // [decoder_batch_size]
    torch::Tensor         lm_output_indexes;  // selected output rows
    // Compact int64 token rows for context scoring; cached/unselected rows are omitted.
    torch::Tensor custom_output_indexes;
    // Kept for ModelInputsLogger/legacy micro-batch consumers; the async
    // scheduling redesign no longer populates it (stays undefined).
    torch::Tensor lm_output_lengths;        // [total_batch_size]
    torch::Tensor prefix_lengths;           // [context_batch_size]
    // First token of this request's FULL cache-store write; zero on its first chunk.
    torch::Tensor cache_store_publish_start_tokens;  // [context_batch_size], optional
    torch::Tensor sequence_lengths_plus_1;  // optional CUDA mirror for target-verify linear attention

    torch::Tensor combo_tokens_type_ids;  // [cumulated_seq_len]
    torch::Tensor combo_position_ids;     // [cumulated_seq_len]

    // for mtp model
    torch::Tensor last_hidden_states;

    torch::Tensor attention_mask;  // [batch_size, seq_len, seq_len]

    // - single-type cache: [batch_size, block_nums]
    // - hybrid cache: [group_nums, batch_size, block_nums]
    torch::Tensor kv_cache_block_id;
    torch::Tensor kv_cache_kernel_block_id;  // [group, batch, kernel_blocks], int32

    std::vector<std::string> kv_cache_group_tags;      // Local payload row -> group identity; not transmitted by TP.
    torch::Tensor            kv_cache_group_types;     // [group_num], int32, Convention: 0 -> LINEAR, 1 -> FULL.
    torch::Tensor            kv_cache_update_mapping;  // [block_copy_num, 3]: payload row, src/dst physical block IDs
    std::map<std::string, torch::Tensor> linear_work_banks; // [batch, 2], tagged physical read/write banks.
    torch::Tensor            kv_cache_copy_token_lengths;  // CPU int32 [copy count]; zero means full copy.

    std::optional<std::vector<torch::Tensor>> multimodal_features;  // all features in gathered stream stored here
    torch::Tensor text_tokens_mask;  // text part in multimodal input tokens [cumulated_seq_len]
    torch::Tensor mm_features_locs;  // features index
    std::optional<std::vector<torch::Tensor>>
        mm_extra_input;  // model-specific extra input (opaque flat 1-D, e.g. deepstack)

    std::optional<std::vector<torch::Tensor>> input_embeddings;  // all input embeddings in gathered stream stored here
    torch::Tensor                             input_embeddings_locs;  // input embeddings index

    torch::Tensor request_id;             // int64, [context_batch_size]
    torch::Tensor request_pd_separation;  // bool, [context_batch_size]
    torch::Tensor cache_keys;             // [context_batch_size]
    // Bytes/physical block/layer for a single group; zero for multiple groups.
    // Per-group addressing must use the corresponding cache layout, not these scalars.
    size_t kv_block_stride_bytes     = 0;
    size_t kv_scale_stride_bytes     = 0;
    size_t seq_size_per_block        = 0;  // tokens/base cache-key block
    size_t kernel_seq_size_per_block = 0;  // tokens/kernel page for single group; 0 for multi-group topology
    bool   pd_separation             = false;
    bool   decode_entrance           = false;
    bool   use_opaque_kv_cache_store = false;

    bool need_all_logits = false;
    // Set when any stream requests return_all_hidden_states. Gates whether the
    // CP prefill exit must materialize the full [seq, hidden] all_hidden_states
    // (true) or may gather only the last-token rows lm_head needs (false).
    bool need_all_hidden_states = false;
    bool skip_lm_head           = false;
    bool capture_hidden_states  = false;
    bool need_moe_gating        = false;
    bool warmup                 = false;
    bool skip_run               = false;
    bool shutdown               = false;
    bool is_fake_stream         = false;

    // Linear attention target verify should write draft tokens mamba states
    // to extra kv_cache blocks when normal inference only write last token mamba state.
    // So, the model has different inference logic for target verify and normal inference.
    // To select correct inference mode, we need to set this flag manually.
    bool is_target_verify = false;
    // Decode's draft commit uses prefill-shaped attention inputs.
    bool is_mtp_decode_commit = false;

    /** Upstream stage activations; excluded from TP input synchronization. */
    std::map<std::string, torch::Tensor> pp_intermediates;

    // not sync to other tp rank
    std::vector<std::string> trace_ids;
    // Logging-only full prefill sequences, including cached prefixes; aligned with request_id.
    std::optional<std::vector<torch::Tensor>> all_input_token_ids;
    std::optional<std::vector<bool>>          request_is_multimodal;

public:
    std::string debugString(bool force = false) const;
};

struct GptModelOutputs {
    torch::Tensor logits;
    // Same selected LM output rows as logits, independent of need_all_logits.
    torch::Tensor hidden_states;
    torch::Tensor all_hidden_states;
    torch::Tensor all_logits;
    torch::Tensor softmax_result;

    std::vector<torch::Tensor> moe_gating;

    // Explicit model-forward output for speculative target features.  Keeping
    // this separate from all_hidden_states lets the executor distinguish a
    // real graph-instance output from the ordinary decoder hidden tensor.
    torch::Tensor mtp_target_hidden_states;
    torch::Tensor routed_experts;
    torch::Tensor qsa_host_row_errors;

    // A single request-visible status. `REPLAYED` means this forward actually
    // executed a captured generation-prefill CUDA Graph; every other non-default value is
    // the readable fallback reason returned through AuxInfo.
    GenerationPrefillCudaGraphStatus generation_prefill_cuda_graph_status{
        GenerationPrefillCudaGraphStatus::NOT_REQUESTED};
    // Actual CUDA Graph batch bucket executed by PyWrappedModel::forward
    // (>0 = captured graph bucket size; 0 = eager forward; -1 = unknown).
    int executed_graph_batch = -1;
    // Selected context rows; undefined when no handler ran on this step.
    torch::Tensor custom_output;
    // The dispatcher turns handler failures into per-stream execution errors.
    std::string custom_output_error;

    /** Downstream activations from a non-last target stage. */
    std::map<std::string, torch::Tensor> pp_intermediates;
};

struct CopyParams {
    const torch::Tensor& dst;
    const torch::Tensor& src;

    void check() const {
        RTP_LLM_CHECK_WITH_INFO(src.scalar_type() == dst.scalar_type(), "copy dst and src need has same type.");
        RTP_LLM_CHECK_WITH_INFO(
            src.nbytes() == dst.nbytes(), "src and dst copy size mismatch: %zu vs %zu", src.nbytes(), dst.nbytes());
    }
};

struct MultiMergeCopyParams {
    void*               dst_ptr;
    std::vector<void*>  src_ptrs;
    std::vector<size_t> copy_size;
    std::vector<size_t> dst_offsets;
};

struct BatchCopyParams {
    enum CopyType : uint32_t {
        D2H = 0,
        H2D = 1,
        D2D = 2,
        H2H = 3,

        // dummy enum indicating number of copy types
        TYPE_SIZE
    };

    struct BatchCopyBuffers {
        std::vector<void*>       dst_ptr;
        std::vector<const void*> src_ptr;
        std::vector<uint64_t>    sizes;
    };

    BatchCopyBuffers copy_buffers[TYPE_SIZE];

    static CopyType  get_copy_type(MemoryType dst_type, MemoryType src_type);
    BatchCopyParams& reserve(CopyType copy_type, size_t size);
    BatchCopyParams& add(void* dst, const void* src, size_t size, CopyType copy_type);
};

struct KvCacheInfo {
    int           layer_num;
    torch::Tensor kv_cache_block_id;  // [batch_size, block_nums], kv cache block offset
    // only meaningful for hybrid cache, per-group block tables, each is [batch_size, block_nums]
    std::vector<torch::Tensor> kv_cache_block_ids_by_group;
    // Base buffer for kv cache blocks. For current cache layout, this represents the base (K) address of kv blocks.
    // V address can be derived by offset/stride when needed.
    torch::Tensor kv_cache_buffer;
    // Optional scale buffer for kv cache quantization (int8/fp8). If set, it should match kv_cache_buffer layout.
    torch::Tensor kv_scale_buffer;
};

struct AttentionCommonInputs {
    // see detailed comments at GptModelInputs
    torch::Tensor input_lengths;     // int32_t, [decoder_batch_size + context_batch_size]
    torch::Tensor sequence_lengths;  // int32_t, [decoder_batch_size]

    std::optional<KvCacheInfo> kv_cache;

    torch::Tensor cu_seqlens;
    torch::Tensor cu_kv_seqlens;
    torch::Tensor kv_seqlens;
    torch::Tensor padding_offset;

    size_t context_batch_size      = 0;
    size_t decoder_batch_size      = 0;
    size_t context_max_seq_len     = 0;
    size_t decoder_max_seq_len     = 0;
    size_t context_token_num       = 0;
    size_t context_total_kv_length = 0;

    torch::Tensor position_ids;
    torch::Tensor attention_mask;
    torch::Tensor linear_bias_slopes;
    torch::Tensor prefix_prompt_lengths;
    int32_t       max_prefix_length = 0;

    ParamsPtr prefill_flash_infer_attn;
    ParamsPtr decode_flash_infer_attn;
};

struct AttentionModuleParams {
    const int32_t layer_id;
    // qkv shape[h_token_num, (head_num + 2 * kv_head_num) * size_per_head]
    const torch::Tensor& input;
    torch::Tensor&       output;  // shape [token_num, size_per_head]

    AttentionCommonInputs&       common;
    const AttentionLayerWeights& weights;
    const AttentionConfigs&      configs;
    const QScheme                qscheme;
    const DataType               compute_type = DataType::TYPE_INVALID;
};

struct MoeConfigs {
    size_t expert_num;
    size_t extra_expert_num = 0;
    size_t top_k;

    bool   normalize_expert_scale = false;
    bool   has_moe_norm           = false;
    bool   use_all_gather         = false;
    size_t ep_rank                = 0;
    size_t ep_size                = 1;
    size_t tp_rank                = 0;
    size_t tp_size                = 1;
    size_t dp_rank                = 0;
    size_t dp_size                = 1;

    int    scoring_func          = 0;  // 0: softmax, 1: sigmoid
    int    topk_group            = 1;
    int    n_group               = 1;
    double routed_scaling_factor = 1.0;  // used in deepseek v2 and glm4 moe

    bool enable_eplb = false;
    // NOTE(yinzhi): not used yet
    EplbBalanceMethod balance_method = EplbBalanceMethod::EQUAL;
};

struct FfnConfigs {
    ActivationType            activation_type;
    std::optional<MoeConfigs> moe_configs = std::nullopt;
};

struct GreedySamplingBuffers {
    torch::Tensor seed_host;
    torch::Tensor offset_host;
    torch::Tensor output_ids_ptrs_host;
    size_t        max_batch_size = 0;
};

struct GreedyParams {
    torch::Tensor logits;            // [batch_size, vocab_size_padded], mutable for in-place penalty
    torch::Tensor input_lengths;     // [batch_size]
    torch::Tensor sequence_lengths;  // [batch_size]
    torch::Tensor token_ids;         // [batch_size, max_input_length + 1]
    size_t        step;

    torch::Tensor top_k;
    torch::Tensor top_p;
    torch::Tensor temperature;

    std::optional<torch::Tensor> repetition_penalty;
    std::optional<torch::Tensor> no_repeat_ngram_size;

    std::optional<torch::Tensor> cum_log_probs;
    std::optional<torch::Tensor> output_log_probs;

    bool return_original_all_probs = false;

    std::optional<torch::Tensor> output_all_probs;
    std::optional<torch::Tensor> presence_penalty;
    std::optional<torch::Tensor> frequency_penalty;
    std::optional<torch::Tensor> do_sample;

    std::vector<at::Generator> generator;
    GreedySamplingBuffers*     sampling_buffers = nullptr;
};

struct GreedyOutput {
    torch::Tensor success;
};

struct BeamSearchParams {
    // logits is modified inplace to save memory — callers must not reuse it after the call.
    torch::Tensor logits;            // [batch_size, num_beams_in, vocab_size]
    torch::Tensor token_ids;         // [batch_size, num_beams_in, max_seq_len]
    torch::Tensor input_lengths;     // [batch_size, num_beams_in]
    torch::Tensor sequence_lengths;  // [batch_size, num_beams_in]
    torch::Tensor cum_log_probs;     // [batch_size, num_beams_in]
    size_t        num_beams_out = 0;
};

struct BeamSearchOutput {
    torch::Tensor token_ids;         // [batch_size, num_beams_out, max_seq_len]
    torch::Tensor input_lengths;     // [batch_size, num_beams_out]
    torch::Tensor sequence_lengths;  // [batch_size, num_beams_out]
    torch::Tensor cum_log_probs;     // [batch_size, num_beams_out]
    torch::Tensor beam_indices;      // [batch_size, num_beams_out]
};

struct BroadcastParams {
    const std::vector<torch::Tensor>& buffers;
    const int64_t                     root;
    ParallelMode                      mode = ParallelMode::TP;
};

enum class ReduceOp {
    Sum  = 0,
    Prod = 1,
    Max  = 2,
    Min  = 3,
    Avg  = 4,
};

struct AllReduceParams {
    torch::Tensor  buffer;
    const ReduceOp op;
    ParallelMode   mode = ParallelMode::TP;
    torch::Tensor  dest;  // undefined = no separate dest
};

struct AllReduceOutput {
    torch::Tensor buffer;
};

struct AllGatherParams {
    const std::vector<torch::Tensor>& recv_buffers;
    ParallelMode                      mode = ParallelMode::TP;
    std::vector<torch::Tensor>        send_buffers;
    bool                              inplace = true;
};

struct RejectionSamplingParams {
    torch::Tensor draft_probs_d;
    torch::Tensor draft_token_ids_d;
    torch::Tensor uniform_samples_d;
    torch::Tensor target_probs_d;
    torch::Tensor target_token_ids_d;
    torch::Tensor output_token_ids_d;
    torch::Tensor output_accepted_token_num_d;
    torch::Tensor do_sample_d;
    /**
     * True selects an implicit point-mass proposal distribution: q is 1 at
     * each draft token and 0 elsewhere. The kernel does not read draft_probs_d,
     * so that tensor may be undefined.
     * PP uses this for greedy MTP, DSpARK handoff padding and fake streams.
     * Normal DSpARK proposals carry sampled tokens and dense q; keep this
     * false so verification uses the actual proposal distribution.
     */
    bool draft_probs_point_mass = false;
};

struct RejectionSamplingLaunchConfig {
    int batch_size;
    int num_speculative_tokens;
    int target_vocab_size;
    int target_token_stride;
};

struct MappingDraft2TargetParams {
    torch::Tensor tokens;
    torch::Tensor d2t_map;
    int           batch_size;
    int           token_offset;
    int           token_stride;
};

}  // namespace rtp_llm
