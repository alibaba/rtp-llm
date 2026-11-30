#pragma once

#include <cstdint>
#include <array>
#include <memory>
#include <mutex>
#include <vector>
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "torch/all.h"
#include "rtp_llm/cpp/cache/CacheGroupType.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/config/ConfigModules.h"
#include "rtp_llm/models_py/bindings/core/OpData.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/models/position_ids/PositionIdsGenerator.h"

namespace rtp_llm {

struct TensorHolder;

struct NormalModelInputGathererConfig {
    size_t                      num_layers{};
    size_t                      vocab_size{};
    size_t                      input_vocab_size{};
    bool                        has_positional_encoding{};
    bool                        is_multimodal{};
    bool                        has_engram{};
    PositionIdsStyle            mm_position_ids_style{};
    size_t                      position_id_len_factor{};
    RoleType                    role_type{};
    size_t                      block_stride_bytes{};
    size_t                      scale_stride_bytes{};
    size_t                      seq_size_per_block{};
    size_t                      kernel_seq_size_per_block{};
    size_t                      kernel_blocks_per_kv_block = 1;
    size_t                      kv_cache_group_nums        = 1;
    bool                        use_opaque_kv_cache_store  = false;
    std::vector<CacheGroupType> kv_cache_group_types;
    std::vector<std::string>    kv_cache_group_tags;
    bool                        warm_up{};
    bool                        enable_detail_log{};
    bool                        enable_model_inputs_log{};
};

class NormalModelInputGatherer {
public:
    explicit NormalModelInputGatherer(const NormalModelInputGathererConfig& config);

    // All-or-none batch plan. Empty means the caller must join bookkeeping
    // before constructing StreamGroups or gathering from host stream state.
    StreamGroups::NormalDeviceStates prepareDeviceStateInputs(const std::list<GenerateStreamPtr>& streams) const;

    absl::StatusOr<GptModelInputs>
    gather(const StreamGroups& stream_groups, TensorHolder& host_holder, bool record_lengths = false) const;

    // Build only the CUDA kv_cache_kernel_block_id tensor in group_tags row order.
    // Read-only over streams: no step(), no sibling kv_cache_block_id, no
    // other gather sub-step. Empty input returns an undefined tensor.
    absl::StatusOr<torch::Tensor> gatherKvCacheKernelBlockId(const StreamGroups&             stream_groups,
                                                             const std::vector<std::string>& group_tags,
                                                             TensorHolder&                   host_holder) const;

private:
    GptModelInputs allocateModelInputBuffers(const StreamGroups& stream_groups) const;
    void           initializeKvCacheMetadata(GptModelInputs& model_input) const;
    absl::Status   processDecodeStreams(GptModelInputs& model_input, const StreamGroups& stream_groups) const;
    absl::Status   processContextStreams(GptModelInputs&     model_input,
                                         const StreamGroups& stream_groups,
                                         TensorHolder&       host_holder) const;

    struct PinnedHostFieldPool {
        static constexpr size_t kMaxSlots       = 8;
        static constexpr int64_t kMaxPoolElems  = 4LL * 1024 * 1024;
        mutable std::mutex                      mu;
        mutable std::array<torch::Tensor, kMaxSlots> slots{};
        mutable size_t                          cursor = 0;

        torch::Tensor acquire(c10::IntArrayRef sizes, c10::ScalarType dtype, bool zero_init) const;
    };

    struct PinnedHostPools {
        PinnedHostFieldPool combo_tokens;
        PinnedHostFieldPool engram_token_windows;
        PinnedHostFieldPool input_lengths;
        PinnedHostFieldPool sequence_lengths;
        PinnedHostFieldPool prefix_lengths;
        PinnedHostFieldPool cache_store_publish_start_tokens;
        PinnedHostFieldPool custom_output_indexes;
        PinnedHostFieldPool request_id;
        PinnedHostFieldPool request_pd_separation;
        PinnedHostFieldPool kv_cache_kernel_block_id;
        PinnedHostFieldPool kv_cache_block_id;
        PinnedHostFieldPool cache_keys;
        PinnedHostFieldPool kv_cache_group_types;
        PinnedHostFieldPool kv_cache_update_mapping;
        PinnedHostFieldPool kv_cache_copy_token_lengths;
        PinnedHostFieldPool combo_position_ids;
        PinnedHostFieldPool text_tokens_mask;
        PinnedHostFieldPool mm_features_locs;
        PinnedHostFieldPool mm_features_spans;
        PinnedHostFieldPool lm_output_indexes;
        PinnedHostFieldPool gathered_kernel_block_id;
    };

    NormalModelInputGathererConfig       config_;
    std::unique_ptr<PinnedHostPools>     pinned_pools_;
};

}  // namespace rtp_llm
