#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/embed.h>
#include <torch/extension.h>
#include <c10/core/Event.h>
#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include "rtp_llm/cpp/cache/BufferTypes.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/KVCacheSpecBase.h"
#include "rtp_llm/cpp/model_utils/AttentionConfig.h"
#include "rtp_llm/models_py/bindings/CacheStoreWriter.h"
#include "rtp_llm/models_py/bindings/LinearReplay.h"
#include "rtp_llm/models_py/bindings/ParamsBase.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/Logger.h"

// Per-layer P2P publication hook carried with the model write inputs.
namespace rtp_llm {

using P2PLayerWriteCallback = std::function<bool(size_t,
                                                 int,
                                                 const std::string&,
                                                 const std::vector<int64_t>&,
                                                 const std::vector<int32_t>&,
                                                 int64_t,
                                                 const std::shared_ptr<torch::Event>&,
                                                 int64_t)>;
}  // namespace rtp_llm

namespace torch_ext {

// Per-layer KV cache view. Returned by KVCache::getLayerCache().
// When kernel_seq_size_per_block < seq_size_per_block the tensor is presented at
// kernel-block granularity:
//   MHA: [kernel_block_num, 2, num_kv_heads, kernel_seq_size_per_block, head_dim]
//   MLA: [kernel_block_num, kernel_seq_size_per_block, physical_elements_per_token]
struct LayerKVCache {
    torch::Tensor kv_cache_base;
    torch::Tensor kv_scale_base;
    std::optional<LinearReplayLayerCache> linear_replay;
    torch::Tensor kv_host_base;
    uint32_t      logical_device_blocks = 0;
    int           seq_size_per_block = 0;
    int           layer_id           = -1;
    int           group_id           = -1;
    std::string   tag                = "default";

    LayerKVCache() = default;

    LayerKVCache(torch::Tensor kv_cache_base,
                 int           seq_size_per_block,
                 int           layer_id      = -1,
                 std::string   tag           = "default",
                 torch::Tensor kv_scale_base = {}):
        kv_cache_base(std::move(kv_cache_base)),
        kv_scale_base(std::move(kv_scale_base)),
        seq_size_per_block(seq_size_per_block),
        layer_id(layer_id),
        tag(std::move(tag)) {}
};

/* Layer ids are model-local (0..layerCount()-1): under PP each rank's layout
   is projected to its own stage layers, so local ids may differ from global. */
class KVCache {
public:
    explicit KVCache(rtp_llm::GroupedCacheLayerLayout grouped_layout): grouped_layout_(std::move(grouped_layout)) {}

    LayerKVCache getLayerCache(int layer_id) const {
        validateLayer(layer_id);
        const auto& group = grouped_layout_.topology().soleGroupForLayer(layer_id);
        return getLayerCache(layer_id, group.tag);
    }

    LayerKVCache getLayerCache(int layer_id, const std::string& tag) const {
        validateLayer(layer_id);
        const auto& group        = grouped_layout_.topology().groupForLayer(layer_id, tag);
        const auto& group_layout = grouped_layout_.group(tag);
        const auto  layer        = static_cast<size_t>(layer_id);
        if (group_layout.empty() || !group_layout.hasLayer(layer)) {
            throw std::runtime_error("Layer " + std::to_string(layer_id) + " has no KV cache tensor for tag " + tag);
        }
        auto result = makeLayerCache(layer_id, group, group_layout.at(layer));
        result.group_id = static_cast<int>(grouped_layout_.topology().groupIdForTag(tag));
        const auto replay_group = linear_replay_by_tag_.find(tag);
        if (replay_group != linear_replay_by_tag_.end() && layer < replay_group->second.size()) {
            result.linear_replay = replay_group->second[layer];
        }
        return result;
    }

    void setLinearReplayByTag(std::map<std::string, std::vector<std::optional<LinearReplayLayerCache>>> replay) {
        linear_replay_by_tag_ = std::move(replay);
    }

    std::vector<LayerKVCache> getLayerCacheGroups(int layer_id) const {
        validateLayer(layer_id);
        const auto  layer = static_cast<size_t>(layer_id);
        const auto& tags  = grouped_layout_.topology().layer(layer_id).group_tags;

        std::vector<LayerKVCache> layer_caches;
        layer_caches.reserve(tags.size());
        for (const auto& tag : tags) {
            const auto& group_layout = grouped_layout_.group(tag);
            if (group_layout.empty() || !group_layout.hasLayer(layer)) {
                continue;
            }
            layer_caches.push_back(getLayerCache(layer_id, tag));
        }
        return layer_caches;
    }

    std::vector<std::string> groupTags() const {
        return grouped_layout_.topology().groupTags();
    }

    size_t layerCount() const {
        return grouped_layout_.topology().layers().size();
    }

    int getSeqSizePerBlock(const std::string& tag) const {
        return static_cast<int>(grouped_layout_.topology().group(tag).seqSizePerBlock());
    }

    int getKernelSeqSizePerBlock(const std::string& tag) const {
        return static_cast<int>(grouped_layout_.topology().group(tag).kernelSeqSizePerBlock());
    }

    uint32_t getPrefillStagingBlocks(const std::string& tag) const {
        return grouped_layout_.group(tag).stagingBlocks();
    }

    uint32_t getPrefillStagingLayers(const std::string& tag) const {
        return grouped_layout_.group(tag).stagingLayers();
    }

    torch::Tensor getBlockGenerations(const std::string& tag) const {
        return grouped_layout_.group(tag).blockGenerations();
    }

    // Entry count of the exposed layer-cache view; zero for non-opaque specs.
    size_t getEntriesPerBlock(const std::string& tag) const;

private:
    std::map<std::string, std::vector<std::optional<LinearReplayLayerCache>>> linear_replay_by_tag_;
    void validateLayer(int layer_id) const {
        if (layer_id < 0 || static_cast<size_t>(layer_id) >= layerCount()) {
            throw std::runtime_error("Invalid layer index: " + std::to_string(layer_id));
        }
    }

    static int64_t kernelBlocksPerPhysicalBlock(const rtp_llm::GroupBase& group) {
        return static_cast<int64_t>(group.kernelBlocksPerKvBlock());
    }

    static torch::Tensor reshapeMlaTensor(const torch::Tensor& tensor,
                                          int64_t              physical_block_num,
                                          int64_t              kernel_block_num,
                                          int64_t              kernel_seq_size,
                                          const char*          tensor_name,
                                          const std::string&   tag) {
        if (!tensor.defined()) {
            return {};
        }
        RTP_LLM_CHECK_WITH_INFO(tensor.is_contiguous(), "%s for tag=%s must be contiguous", tensor_name, tag.c_str());
        RTP_LLM_CHECK_WITH_INFO(tensor.dim() > 0 && tensor.size(0) == physical_block_num,
                                "%s physical block count mismatch for tag=%s: got=%ld expected=%ld",
                                tensor_name,
                                tag.c_str(),
                                tensor.dim() > 0 ? tensor.size(0) : -1,
                                physical_block_num);
        const int64_t page_elements = kernel_block_num * kernel_seq_size;
        RTP_LLM_CHECK_WITH_INFO(page_elements > 0 && tensor.numel() % page_elements == 0,
                                "%s elements=%ld must be divisible by kernel page elements=%ld for tag=%s",
                                tensor_name,
                                tensor.numel(),
                                page_elements,
                                tag.c_str());
        return tensor.view({kernel_block_num, kernel_seq_size, tensor.numel() / page_elements});
    }

    LayerKVCache
    makeLayerCache(int layer_id, const rtp_llm::GroupBase& group, const rtp_llm::BlockBufferPtrInfo& buffers) const {
        RTP_LLM_CHECK_WITH_INFO(buffers.kv_addr.defined(),
                                "KV cache tensor must be defined for layer=%d tag=%s",
                                layer_id,
                                group.tag.c_str());

        LayerKVCache result(
            buffers.kv_addr, static_cast<int>(group.seqSizePerBlock()), layer_id, group.tag, buffers.kv_scale_addr);

        const auto spec_type = group.spec->type;
        if (group.policy.group_type != rtp_llm::CacheGroupType::FULL
            || spec_type == rtp_llm::KVCacheSpecType::LinearAttention
            || spec_type == rtp_llm::KVCacheSpecType::OpaqueState) {
            return result;
        }

        const int64_t physical_block_num  = buffers.kv_addr.size(0);
        const int64_t blocks_per_physical = kernelBlocksPerPhysicalBlock(group);
        const int64_t kernel_block_num    = physical_block_num * blocks_per_physical;
        const int64_t kernel_seq_size     = static_cast<int64_t>(group.kernelSeqSizePerBlock());
        result.seq_size_per_block         = static_cast<int>(kernel_seq_size);

        if (spec_type == rtp_llm::KVCacheSpecType::MultiHeadAttention) {
            const int64_t local_kv_heads = static_cast<int64_t>(group.localKvHeadNum());
            RTP_LLM_CHECK_WITH_INFO(local_kv_heads > 0, "MHA tag=%s has no local KV heads", group.tag.c_str());
            const int64_t physical_seq_size = static_cast<int64_t>(group.seqSizePerBlock());
            const int64_t k_block_elems     = static_cast<int64_t>(group.spec->k_block_size());
            RTP_LLM_CHECK_WITH_INFO(k_block_elems > 0 && k_block_elems % (local_kv_heads * physical_seq_size) == 0,
                                    "MHA tag=%s cannot derive head dimension from k_block_size=%ld heads=%ld seq=%ld",
                                    group.tag.c_str(),
                                    k_block_elems,
                                    local_kv_heads,
                                    physical_seq_size);
            const int64_t head_dim = k_block_elems / (local_kv_heads * physical_seq_size);
            RTP_LLM_CHECK_WITH_INFO(
                buffers.kv_addr.is_contiguous(), "MHA KV cache base for tag=%s must be contiguous", group.tag.c_str());
            const int64_t expected_numel = kernel_block_num * 2 * local_kv_heads * kernel_seq_size * head_dim;
            RTP_LLM_CHECK_WITH_INFO(buffers.kv_addr.numel() == expected_numel,
                                    "MHA KV cache elements=%ld expected=%ld for layer=%d tag=%s",
                                    buffers.kv_addr.numel(),
                                    expected_numel,
                                    layer_id,
                                    group.tag.c_str());
            result.kv_cache_base =
                buffers.kv_addr.view({kernel_block_num, 2, local_kv_heads, kernel_seq_size, head_dim});
            if (buffers.kv_scale_addr.defined()) {
                RTP_LLM_CHECK_WITH_INFO(buffers.kv_scale_addr.is_contiguous() && buffers.kv_scale_addr.dim() > 0
                                            && buffers.kv_scale_addr.size(0) == physical_block_num
                                            && buffers.kv_scale_addr.numel() % kernel_block_num == 0,
                                        "MHA scale tensor cannot be expanded for layer=%d tag=%s",
                                        layer_id,
                                        group.tag.c_str());
                result.kv_scale_base =
                    buffers.kv_scale_addr.view({kernel_block_num, buffers.kv_scale_addr.numel() / kernel_block_num});
            }
            return result;
        }

        if (spec_type == rtp_llm::KVCacheSpecType::MultiHeadLatentAttention) {
            if (buffers.kv_host_addr.defined()) {
                const int64_t logical_device_blocks = buffers.logical_device_blocks;
                const int64_t host_blocks           = buffers.kv_host_addr.size(0);
                const int64_t device_view_blocks    = physical_block_num;
                RTP_LLM_CHECK_WITH_INFO(logical_device_blocks > 0 && host_blocks > 0
                                            && logical_device_blocks + host_blocks == group.block_num
                                            && device_view_blocks > logical_device_blocks
                                            && !buffers.kv_scale_addr.defined(),
                                        "invalid split MLA storage for layer=%d tag=%s",
                                        layer_id,
                                        group.tag.c_str());
                const auto kernel_blocks_per_page = kernelBlocksPerPhysicalBlock(group);
                result.logical_device_blocks      = buffers.logical_device_blocks;
                result.kv_cache_base              = reshapeMlaTensor(buffers.kv_addr,
                                                        device_view_blocks,
                                                        device_view_blocks * kernel_blocks_per_page,
                                                        kernel_seq_size,
                                                        "MLA device and working-set tensor",
                                                        group.tag);
                result.kv_host_base               = reshapeMlaTensor(buffers.kv_host_addr,
                                                       host_blocks,
                                                       host_blocks * kernel_blocks_per_page,
                                                       kernel_seq_size,
                                                       "MLA host backing tensor",
                                                       group.tag);
                return result;
            }
            result.kv_cache_base = reshapeMlaTensor(buffers.kv_addr,
                                                    physical_block_num,
                                                    kernel_block_num,
                                                    kernel_seq_size,
                                                    "MLA KV cache tensor",
                                                    group.tag);
            result.kv_scale_base = reshapeMlaTensor(buffers.kv_scale_addr,
                                                    physical_block_num,
                                                    kernel_block_num,
                                                    kernel_seq_size,
                                                    "MLA scale/indexer tensor",
                                                    group.tag);
            return result;
        }

        if (spec_type == rtp_llm::KVCacheSpecType::OpaqueKV) {
            RTP_LLM_CHECK_WITH_INFO(buffers.kv_addr.is_contiguous() && buffers.kv_addr.numel() % kernel_block_num == 0,
                                    "opaque KV cache cannot be expanded for layer=%d tag=%s",
                                    layer_id,
                                    group.tag.c_str());
            result.kv_cache_base = buffers.kv_addr.view({kernel_block_num, buffers.kv_addr.numel() / kernel_block_num});
        }
        return result;
    }

    const rtp_llm::GroupedCacheLayerLayout grouped_layout_;
};

struct PyModelInitResources {
    std::optional<KVCache> kv_cache;
    bool                   is_speculative         = false;
    bool                   is_decode_role         = false;
    int64_t                max_context_batch_size = 1;
};

struct PyCacheStoreInputs {
    // Eligible non-warmup PD-prefill work item, filtered by PyWrappedModel before entering Python.
    torch::Tensor                  input_lengths_host;     // int32, [decoder + context]
    torch::Tensor                  prefix_lengths_host;    // int32, [context]
    torch::Tensor                  publish_start_tokens;   // CPU int32, [context]; required for nonempty Prefill writes
    torch::Tensor                  host_kv_cache_offset;   // int32, [batch, tag-local blocks]
    torch::Tensor                  request_id;             // int64, [context]
    torch::Tensor                  request_pd_separation;  // bool, [context]
    torch::Tensor                  cache_keys;             // int64, [context, global key width]
    torch::Tensor                  request_deadline_ms;
    rtp_llm::P2PLayerWriteCallback p2p_layer_write;
    /** Null for ready host metadata; otherwise records D2H completion separately from KV readiness. */
    std::shared_ptr<torch::Event> metadata_ready_event;
};

struct PyPrefillCudaGaphCopyParams {
    // for embedding model cuda graph capture, the attenton batch size is padded to max_batch_size,
    // so we can't get the real batch size for `copy kernel` using `input_lengths.size(0)`(which is max_batch_size).
    // Keep this scalar in fixed-address device memory: captured kernels read it
    // directly and replay preparation updates it with stream ordering.
    torch::Tensor cuda_graph_prefill_batch_size = torch::empty(0);
    int           max_seq_len                   = 0;
    int           max_batch_size                = 0;
};

struct PyContextParallelParams {
    torch::Tensor prefill_qkv_restore_indice_cpu;
    torch::Tensor prefill_qkv_padding_mask_cpu;
    torch::Tensor prefill_mm_spans;
    torch::Tensor prefill_cp_padding_lengths;
    torch::Tensor prefill_cp_chunk_lengths;
    torch::Tensor prefill_shuffle_indices;
    torch::Tensor prefill_qkv_restore_indice;
    torch::Tensor prefill_qkv_padding_mask;
    torch::Tensor prefill_actual_input_lengths_cpu;
    torch::Tensor prefill_prefix_lengths_cpu;
};

// Naming convention: the host (pinned CPU) tensor uses the bare name; its device (CUDA)
// counterpart carries a _device suffix.
struct PyAttentionInputs {
    bool          is_prefill{false};
    bool          is_target_verify{false};
    bool          is_draft_extend{false};
    std::optional<rtp_llm::LinearReplayInputs> linear_replay;
    bool          is_packed_target_verify{false};
    torch::Tensor prefix_lengths;
    torch::Tensor sequence_lengths;
    torch::Tensor input_lengths;
    torch::Tensor mtp_indexer_seed_rows;
    // Group-local kernel-granularity block IDs for attention compute.
    // Shape: [batch, max_kernel_blocks].
    torch::Tensor kv_cache_kernel_block_id;
    torch::Tensor kv_cache_kernel_block_id_device;
    // Group-local physical block IDs dedicated for cache store.
    // Shape: [batch, max_blocks].
    torch::Tensor    kv_cache_block_id;
    torch::Tensor    kv_cache_block_id_device;
    caffe2::TypeMeta dtype;
    // Cumulative sequence lengths for attention kernels (e.g. FusedRopeKVCacheDecodeOp).
    // cu_seqlens_device lives on CUDA device; cu_seqlens is its pinned-memory CPU mirror
    // used for CUDA graph replay (write host -> async copy to device, avoiding GPU-side fills).
    torch::Tensor cu_seqlens;
    torch::Tensor cu_seqlens_device;
    torch::Tensor cu_kv_seqlens_device;  // device only (no host mirror needed)
    torch::Tensor decode_cu_seqlens;
    // Exact host KV total, or -1 when a model explicitly supports device-only
    // attention metadata. In that case cu_kv_seqlens_device's live tail is
    // authoritative; CUDA graph padding consumes that device value directly.
    int           context_total_kv_length = 0;
    int           total_tokens            = 0;
    torch::Tensor padding_offset;
    torch::Tensor combo_position_ids;

    // for write cache store
    std::optional<PyCacheStoreInputs>          cache_store_inputs;
    std::shared_ptr<rtp_llm::CacheStoreWriter> cache_store_writer;

    std::optional<PyPrefillCudaGaphCopyParams> prefill_cuda_graph_copy_params;
    bool                                       is_s_padded = false;
    // Device-side mirrors of host tensors, managed by C++ for fused D2D copy in CUDA graph.
    torch::Tensor prefix_lengths_device;
    torch::Tensor sequence_lengths_plus_1_device;
    torch::Tensor input_lengths_device;
    torch::Tensor decode_cu_seqlens_device;

    // CUDA Graph mode flags
    bool is_cuda_graph = false;  // True when running in CUDA graph mode (capture or replay)

    std::optional<PyContextParallelParams> context_parallel_info;

    // Headwise attention config (Python dict or None).
    py::object headwise_config{py::none()};
};

struct BertEmbeddingInputs {
    torch::Tensor combo_position_ids;
    torch::Tensor position_encoding;
    torch::Tensor combo_tokens_type_ids;
    torch::Tensor token_type_embedding;
    float         input_embedding_scalar{1.0};
};

struct PyEmbeddingInputs {
    torch::Tensor combo_tokens_type_ids;
    torch::Tensor text_tokens_mask;
};

struct PyMultimodalInputs {
    torch::Tensor              mm_features_spans;
    std::vector<torch::Tensor> multimodal_features;
    torch::Tensor              mm_features_locs;
    std::vector<torch::Tensor> mm_extra_input;
};

using AttentionInputsByTag = std::map<std::string, PyAttentionInputs>;

// PP stage-boundary tensors; keys are model-defined ("hidden_states" + "residual" for fused-residual models).
using PPIntermediates = std::map<std::string, torch::Tensor>;

struct PyModelInputs {
    torch::Tensor      input_ids;
    torch::Tensor      input_hiddens;
    torch::Tensor      combo_position_ids;
    PyEmbeddingInputs  embedding_inputs;
    PyMultimodalInputs multimodal_inputs;
    // C++ common/single-group fast path. Python sees this field through a
    // property which returns either this object or attention_inputs_by_tag.
    PyAttentionInputs    attention_inputs;
    AttentionInputsByTag attention_inputs_by_tag;
    BertEmbeddingInputs  bert_embedding_inputs;
    torch::Tensor        engram_token_windows;
    // CP-local CPU history owned by normal prefill; undefined for decode and graphs.
    torch::Tensor engram_token_windows_host;
    bool          need_all_logits        = true;
    bool          need_all_hidden_states = true;

    // Internal homogeneous-batch signal; not part of the Generate RPC/config surface.
    bool capture_hidden_states = false;

    /** PP boundary tensors received from the upstream stage; empty under pp_size=1. */
    PPIntermediates pp_intermediates;

    // Fixed-address int32 [layers, local_experts] accumulators; undefined when monitoring is disabled.
    torch::Tensor expert_token_counts;

    // Optional aliases to host metadata retained by the input owner. Encoder
    // scheduling can consume these without synchronizing device tensors.
    torch::Tensor input_ids_host;
    torch::Tensor text_tokens_mask_host;

    bool hasAttentionInputsByTag() const {
        return !attention_inputs_by_tag.empty();
    }
};

struct PyModelOutputs {
    // Canonical final hidden states consumed by LM head/sampler/response.
    torch::Tensor hidden_states;
    // Optional packed auxiliary payload consumed only by the capture side path.
    std::optional<torch::Tensor> captured_hidden_states;
    // Recoverable capture-only diagnostic. Canonical serving output remains valid.
    std::optional<std::string> capture_error;
    // Optional model-side features consumed by speculative decoders.  This is
    // a first-class forward output because CUDA graph replay does not execute
    // Python and therefore cannot safely recover it from mutable model state.
    torch::Tensor mtp_target_hidden_states;
    /** PP boundary tensors returned by non-last stages; empty on the last stage. */
    PPIntermediates pp_intermediates;
    // Optional V4.1 confidence-head hidden contribution: CUDA FP32 [B*gamma, 1],
    // computed from pre-norm proposal hidden. The sampler adds the Markov term.
    // Explicit output ownership lets CUDA graph replay return current values.
    torch::Tensor dspark_confidence_hidden_logits;

    PyModelOutputs() = default;

    PyModelOutputs(torch::Tensor hidden_states): hidden_states(std::move(hidden_states)) {}

    PyModelOutputs(torch::Tensor hidden_states, torch::Tensor mtp_target_hidden_states):
        hidden_states(std::move(hidden_states)), mtp_target_hidden_states(std::move(mtp_target_hidden_states)) {}

    PyModelOutputs(torch::Tensor hidden_states,
                   torch::Tensor mtp_target_hidden_states,
                   torch::Tensor dspark_confidence_hidden_logits):
        hidden_states(std::move(hidden_states)),
        mtp_target_hidden_states(std::move(mtp_target_hidden_states)),
        dspark_confidence_hidden_logits(std::move(dspark_confidence_hidden_logits)) {}
};

void registerPyOpDefs(pybind11::module& m);

}  // namespace torch_ext
