#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include "rtp_llm/cpp/utils/ProfilingScope.h"
#include "torch/all.h"
#include "rtp_llm/cpp/cache/Types.h"
#include "rtp_llm/cpp/engine_base/schedulers/SchedulerUtils.h"
#include "rtp_llm/cpp/engine_base/EmbeddingIdRange.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalInputUtils.h"
#include "rtp_llm/cpp/normal_engine/NormalModelInputGatherer.h"
#include "rtp_llm/cpp/normal_engine/EngramTokenHistory.h"
#include "rtp_llm/cpp/utils/AssertUtils.h"
#include "rtp_llm/cpp/utils/StatusUtil.h"

namespace rtp_llm {

namespace {

bool ordinaryStreamHasBlockTable(const GenerateStreamPtr& stream) {
    return stream->curBlocksNum() > 0;
}

size_t blockTableWidth(const StreamGroups& stream_groups, const std::vector<std::string>& tags, bool kernel) {
    size_t width = 0;
    auto   visit = [&](const GenerateStreamPtr& stream, bool decode) {
        const auto state = stream->getMtpAsyncDeviceState();
        if (decode && GenerateStream::hasMtpCacheSnapshot(state)) {
            RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                                    "MTP cache snapshots require one non-beam sequence per stream");
            const auto& table = kernel ? state.next_kv_cache_kernel_block_id_gpu : state.next_kv_cache_block_id_gpu;
            RTP_LLM_CHECK_WITH_INFO(table.defined() && table.is_cuda() && table.scalar_type() == torch::kInt32
                                        && table.dim() == 3 && table.size(1) == 1,
                                    "MTP cache snapshot must be a CUDA int32 [group,1,blocks] tensor");
            RTP_LLM_CHECK_WITH_INFO(static_cast<size_t>(table.size(0)) == tags.size(),
                                    "MTP cache snapshot group count differs from gather tags");
            width = std::max(width, static_cast<size_t>(table.size(2)));
            return;  // The bookkeeping worker owns the host rows while this snapshot is published.
        }
        // An entirely empty ordinary resource keeps the absent-table contract;
        // only a resource with physical rows must contain every configured tag.
        if (!ordinaryStreamHasBlockTable(stream)) {
            return;
        }
        const auto& resource = *stream->kvCachePtr();
        for (int batch = 0; batch < stream->currentBatchSize(); ++batch) {
            for (const auto& tag : tags) {
                const auto& ids = resource.cacheResource(batch).blockIds(tag);
                width           = std::max(width, ids.blocksNum() * (kernel ? ids.kernelBlocksPerKvBlock() : 1));
            }
        }
    };
    for (const auto& stream : stream_groups.decodeStreams()) {
        visit(stream, true);
    }
    for (const auto& stream : stream_groups.contextStreams()) {
        visit(stream, false);
    }
    RTP_LLM_CHECK_WITH_INFO(width <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                            "block table width exceeds tensor dimension range");
    return width;
}

bool asyncDebugEnabled() {
    const char* env = std::getenv("RTP_LLM_ASYNC_DEBUG");
    return env != nullptr && std::string(env) == "1";
}

bool deviceInputEnabled() {
    const char* env = std::getenv("RTP_LLM_DEVICE_INPUT");
    return env != nullptr && std::string(env) == "1";
}

struct GatherModelInputContext {
    int               input_vocab_size;
    bool              need_cal_position_id;
    size_t            max_blocks_num;
    int*              merged_tokens;
    int*              input_lengths;
    int*              lm_output_indexes;
    int*              combo_position_ids;
    GroupBlockIdPair* kv_cache_update_mapping;
    int32_t*          kv_cache_copy_token_lengths;
    int               batch_idx;
    int*              sequence_lengths;
    bool              has_multimodal_input;
    bool              has_mm_extra_input;
    size_t            total_decode_batch_size;
    int*              prefix_lengths;
    int*              prefix_lengths_host;
    int*              merged_text_mask;
    int*              mm_features_locs;
    int64_t*          mm_features_spans;
    int               token_idx;
    int               cum_output_seq_len;
    int               mm_feature_index;
};

enum class GatherContextMode {
    DECODE,
    CONTEXT
};

// Single source of truth for "this model needs per-token position ids in the
// gather buffers".  prepareDeviceStateInputs admits an async device state with
// a valid context_position_ids anchor only under this predicate, and
// processDecodeStreams / createGatherContext generate positions under the same
// one; keeping them in one function prevents the anchor-capture gate and the
// position-generation gate from diverging (an undefined anchor would otherwise
// reach generateNextPositionId).
bool needsGatherPositions(const NormalModelInputGathererConfig& config) {
    return config.mm_position_ids_style != PositionIdsStyle::DEFAULT || config.has_positional_encoding;
}

bool hasMultimodalContextInput(const NormalModelInputGathererConfig& config, const StreamGroups& stream_groups) {
    // Request-level multimodal features remain attached after prefill, while
    // mmFeaturesLen counts context rows only. Decode must not surface the
    // prefill-only token mask/location buffers (notably during graph replay).
    return config.is_multimodal && stream_groups.mmFeaturesLen() > 0;
}

GatherModelInputContext createGatherContext(const NormalModelInputGathererConfig& config,
                                            GptModelInputs&                       model_input,
                                            const StreamGroups&                   stream_groups,
                                            GatherContextMode                     mode) {
    GatherModelInputContext ctx{};
    ctx.input_vocab_size =
        config.input_vocab_size ? static_cast<int>(config.input_vocab_size) : static_cast<int>(config.vocab_size);
    ctx.need_cal_position_id = needsGatherPositions(config);
    ctx.max_blocks_num       = model_input.kv_cache_block_id.defined() ? model_input.kv_cache_block_id.size(2) : 0;
    ctx.merged_tokens        = model_input.combo_tokens.data_ptr<int32_t>();
    ctx.input_lengths        = model_input.input_lengths.data_ptr<int32_t>();
    ctx.sequence_lengths     = model_input.sequence_lengths.data_ptr<int32_t>();
    ctx.combo_position_ids   = ctx.need_cal_position_id ? model_input.combo_position_ids.data_ptr<int32_t>() : nullptr;
    ctx.has_multimodal_input = hasMultimodalContextInput(config, stream_groups);
    ctx.has_mm_extra_input   = config.is_multimodal && stream_groups.hasMMExtraInput();
    ctx.prefix_lengths       = model_input.prefix_lengths.data_ptr<int32_t>();
    ctx.prefix_lengths_host  = nullptr;
    ctx.merged_text_mask     = ctx.has_multimodal_input ? model_input.text_tokens_mask.data_ptr<int32_t>() : nullptr;
    ctx.mm_features_locs     = ctx.has_multimodal_input ? model_input.mm_features_locs.data_ptr<int32_t>() : nullptr;
    ctx.mm_features_spans    = ctx.has_multimodal_input ? model_input.mm_features_spans.data_ptr<int64_t>() : nullptr;

    size_t kv_cache_mapping_offset = 0;
    if (mode == GatherContextMode::DECODE) {
        ctx.batch_idx = 0;
    } else {
        ctx.total_decode_batch_size = stream_groups.totalDecodeBatchSize();
        ctx.batch_idx               = static_cast<int>(ctx.total_decode_batch_size);
        ctx.token_idx               = ctx.batch_idx;
        ctx.mm_feature_index        = 0;
        kv_cache_mapping_offset     = stream_groups.decodeBlockUpdateCopyNum();
    }
    ctx.kv_cache_update_mapping =
        model_input.kv_cache_update_mapping.defined() ?
            reinterpret_cast<GroupBlockIdPair*>(model_input.kv_cache_update_mapping.data_ptr())
                + kv_cache_mapping_offset :
            nullptr;
    ctx.kv_cache_copy_token_lengths =
        model_input.kv_cache_copy_token_lengths.defined() ?
            model_input.kv_cache_copy_token_lengths.data_ptr<int32_t>() + kv_cache_mapping_offset :
            nullptr;

    if (ctx.merged_text_mask) {
        size_t current_tokens_size = stream_groups.modelExecuteTokenSize();
        std::fill(ctx.merged_text_mask, ctx.merged_text_mask + current_tokens_size, 1);
    }

    return ctx;
}

void copyKvCacheBlocksToModelInput(GptModelInputs&             model_input,
                                   const GenerateStreamPtr&    stream,
                                   const BatchKVCacheResource& kv_cache,
                                   int                         stream_batch_idx,
                                   int                         model_batch_idx) {
    if (!model_input.kv_cache_kernel_block_id.defined() || kv_cache.curBlocksNum() == 0) {
        return;
    }
    RTP_LLM_CHECK_WITH_INFO(model_input.kv_cache_kernel_block_id.dim() == 3,
                            "hybrid kv_cache_kernel_block_id must be 3-D");
    RTP_LLM_CHECK_WITH_INFO(model_input.kv_cache_block_id.dim() == 3, "hybrid kv_cache_block_id must be 3-D");

    const size_t batch = model_input.kv_cache_kernel_block_id.size(1);
    RTP_LLM_CHECK_WITH_INFO(kv_cache.groupNums() == model_input.kv_cache_kernel_block_id.size(0)
                                && model_input.kv_cache_group_tags.size() == static_cast<size_t>(kv_cache.groupNums())
                                && model_batch_idx >= 0 && static_cast<size_t>(model_batch_idx) < batch,
                            "kernel block table group or batch exceeds destination");
    int32_t* kernel_dst_base = model_input.kv_cache_kernel_block_id.data_ptr<int32_t>();
    int32_t* store_dst_base  = model_input.kv_cache_block_id.data_ptr<int32_t>();

    for (size_t row = 0; row < model_input.kv_cache_group_tags.size(); ++row) {
        const auto& tag       = model_input.kv_cache_group_tags[row];
        const auto& block_ids = kv_cache.cacheResource(stream_batch_idx).blockIds(tag);
        RTP_LLM_CHECK_WITH_INFO(block_ids.blocksNum() * block_ids.kernelBlocksPerKvBlock()
                                    <= static_cast<size_t>(model_input.kv_cache_kernel_block_id.size(2)),
                                "kernel block ids exceed destination row for tag=%s",
                                tag.c_str());
        int32_t* kernel_dst =
            kernel_dst_base
            + (row * batch + static_cast<size_t>(model_batch_idx)) * model_input.kv_cache_kernel_block_id.size(2);
        const bool borrowed = stream->streamCacheResource().copyChunkKernelBlocks(stream_batch_idx, tag, kernel_dst);
        if (!borrowed) {
            const auto& kernel_blocks = block_ids.kernelBlocks();
            std::memcpy(kernel_dst, kernel_blocks.data(), kernel_blocks.size() * sizeof(int32_t));
        }

        const auto& physical_blocks = kv_cache.blocks(stream_batch_idx, tag);
        RTP_LLM_CHECK_WITH_INFO(physical_blocks.size() <= static_cast<size_t>(model_input.kv_cache_block_id.size(2)),
                                "physical block ids exceed destination row for tag=%s",
                                tag.c_str());
        int32_t* store_dst =
            store_dst_base
            + (row * batch + static_cast<size_t>(model_batch_idx)) * model_input.kv_cache_block_id.size(2);
        if (borrowed && stream->isMiddleChunk()) {
            // Cyclic banks will be overwritten; publish them only after the final chunk.
            // Mask padding too: the publisher tests the entire batch-width row.
            std::fill_n(store_dst, model_input.kv_cache_block_id.size(2), NULL_BLOCK_IDX);
        } else {
            std::memcpy(store_dst, physical_blocks.data(), physical_blocks.size() * sizeof(int32_t));
        }
    }
}

absl::Status validateMultimodalProducerContract(const GenerateStreamPtr& stream,
                                                size_t                   current_token_count,
                                                bool                     multimodal_enabled,
                                                std::vector<int>*        text_token_mask) {
    const auto mm_features    = stream->multimodalFeatures();
    const auto mm_locs        = stream->multimodalLocations();
    const auto generate_input = stream->generateInput();
    const bool has_features   = !mm_features.empty();
    const bool has_locs       = mm_locs.defined() && mm_locs.numel() > 0;
    const bool has_mask = generate_input->text_tokens_mask.has_value() && generate_input->text_tokens_mask->defined()
                          && generate_input->text_tokens_mask->numel() > 0;

    text_token_mask->clear();
    if (!has_features && !has_locs && !has_mask) {
        return absl::OkStatus();
    }
    if (!multimodal_enabled) {
        return absl::InvalidArgumentError("stream [" + std::to_string(stream->streamId())
                                          + "] multimodal producer state was provided to a non-multimodal model");
    }
    if (!has_features || !has_locs || !has_mask) {
        return absl::InvalidArgumentError(
            "stream [" + std::to_string(stream->streamId())
            + "] incomplete multimodal producer state: features, mm_locs, and text_tokens_mask must be provided "
              "together");
    }
    if (!mm_locs.device().is_cpu() || mm_locs.scalar_type() != torch::kInt32 || mm_locs.dim() != 1
        || !mm_locs.is_contiguous()) {
        return absl::InvalidArgumentError("stream [" + std::to_string(stream->streamId())
                                          + "] mm_locs must be a contiguous CPU int32 1D tensor");
    }
    if (mm_locs.numel() != static_cast<int64_t>(mm_features.size())) {
        return absl::InvalidArgumentError(
            "stream [" + std::to_string(stream->streamId()) + "] mm_locs count " + std::to_string(mm_locs.numel())
            + " does not match multimodal feature count " + std::to_string(mm_features.size()));
    }
    const auto& raw_mask = generate_input->text_tokens_mask.value();
    if (!raw_mask.device().is_cpu() || raw_mask.scalar_type() != torch::kInt32 || raw_mask.dim() != 1
        || !raw_mask.is_contiguous()) {
        return absl::InvalidArgumentError("stream [" + std::to_string(stream->streamId())
                                          + "] text_tokens_mask must be a contiguous CPU int32 1D tensor");
    }
    const int64_t reuse_length = std::max<int64_t>(stream->reuseLength(), 0);
    if (reuse_length > raw_mask.numel()) {
        return absl::InvalidArgumentError("stream [" + std::to_string(stream->streamId()) + "] reuse length "
                                          + std::to_string(reuse_length) + " exceeds text_tokens_mask length "
                                          + std::to_string(raw_mask.numel()));
    }
    const int tail_mask_count = static_cast<int>(raw_mask.numel() - reuse_length);
    RETURN_IF_STATUS_ERROR(validateTextTokensMaskLength(stream->streamId(),
                                                        raw_mask.data_ptr<int32_t>() + reuse_length,
                                                        tail_mask_count,
                                                        static_cast<int>(current_token_count)));
    text_token_mask->assign(raw_mask.data_ptr<int32_t>() + reuse_length,
                            raw_mask.data_ptr<int32_t>() + raw_mask.numel());
    return absl::OkStatus();
}

void gatherMultimodalInputsForContextBatch(const GenerateStreamPtr&    stream,
                                           const std::vector<int>&     text_token_mask,
                                           GatherModelInputContext&    ctx,
                                           std::vector<torch::Tensor>& gathered_mm_features,
                                           std::vector<torch::Tensor>& gathered_mm_extra_input,
                                           TensorHolder&               host_holder) {
    if (!ctx.has_multimodal_input) {
        return;
    }
    std::vector<torch::Tensor> mm_features = stream->multimodalFeatures();
    torch::Tensor              mm_locs     = stream->multimodalLocations();
    if (mm_features.empty()) {
        return;
    }
    auto mm_extra_input = stream->multimodalExtraInput();
    RTP_LLM_CHECK_WITH_INFO(mm_locs.numel() == static_cast<int64_t>(mm_features.size()),
                            "mm_locs count %ld != mm_features count %zu for stream %ld",
                            mm_locs.numel(),
                            mm_features.size(),
                            stream->streamId());
    RTP_LLM_CHECK_WITH_INFO(mm_extra_input.empty() || mm_extra_input.size() == mm_features.size(),
                            "mm_extra_input count %zu != mm_features count %zu for stream %ld",
                            mm_extra_input.size(),
                            mm_features.size(),
                            stream->streamId());

    auto*     mm_locs_data = mm_locs.data_ptr<int32_t>();
    const int reuse_length = stream->reuseLength();
    if (mm_locs.numel() > 1) {
        RTP_LLM_CHECK_WITH_INFO(std::is_sorted(mm_locs_data, mm_locs_data + mm_locs.numel()),
                                "mm_locs must be sorted in ascending order for reuse handling");
    }
    for (int i = 0; i < static_cast<int>(mm_features.size()); ++i) {
        const auto&   mm_feature  = mm_features[i];
        const int64_t feature_len = mm_feature.size(0);
        const int64_t feature_loc = mm_locs_data[i];
        const int64_t feature_end = feature_loc + feature_len;
        if (reuse_length >= feature_end) {
            continue;
        }

        // ViT still runs on and caches the complete image. Only the rows already
        // represented by the reused KV prefix are omitted from this model input.
        // This gatherer owns prefix slicing; downstream injectors receive sliced
        // features with non-negative local locations only.
        const int64_t token_offset    = std::max<int64_t>(reuse_length - feature_loc, 0);
        auto          current_feature = mm_feature.slice(0, token_offset, feature_len).contiguous();
        if (!current_feature.is_cuda()) {
            host_holder.hold_host(current_feature);
            gathered_mm_features.emplace_back(current_feature.to(torch::kCUDA, /*non_blocking=*/true));
        } else {
            gathered_mm_features.emplace_back(std::move(current_feature));
        }

        ctx.mm_features_locs[ctx.mm_feature_index] =
            ctx.token_idx + static_cast<int>(std::max<int64_t>(feature_loc - reuse_length, 0));
        ctx.mm_features_spans[ctx.mm_feature_index * 3]     = ctx.batch_idx - ctx.total_decode_batch_size;
        ctx.mm_features_spans[ctx.mm_feature_index * 3 + 1] = feature_loc;
        ctx.mm_features_spans[ctx.mm_feature_index * 3 + 2] = feature_end;
        ctx.mm_feature_index++;

        if (!mm_extra_input.empty()) {
            auto current_extra_input =
                sliceMultimodalExtraInput(mm_extra_input[i], mm_feature, token_offset, feature_len);
            if (!current_extra_input.is_cuda()) {
                host_holder.hold_host(current_extra_input);
                gathered_mm_extra_input.emplace_back(current_extra_input.to(torch::kCUDA, /*non_blocking=*/true));
            } else {
                gathered_mm_extra_input.emplace_back(std::move(current_extra_input));
            }
        }
    }
    memcpy(ctx.merged_text_mask + ctx.token_idx, text_token_mask.data(), text_token_mask.size() * sizeof(int));
}

void addCacheUpdateCopy(GatherModelInputContext&              ctx,
                        const std::vector<TaggedBlockIdPair>& update_mapping,
                        const std::vector<std::string>&       group_tags,
                        bool                                  use_live_lengths = false) {
    if (!ctx.kv_cache_update_mapping) {
        return;
    }
    for (const auto& mapping : update_mapping) {
        const auto it = std::find(group_tags.begin(), group_tags.end(), mapping.tag);
        RTP_LLM_CHECK_WITH_INFO(
            it != group_tags.end(), "cache update mapping references unknown tag=%s", mapping.tag.c_str());
        const auto row = std::distance(group_tags.begin(), it);
        RTP_LLM_CHECK_WITH_INFO(row <= std::numeric_limits<GroupIdType>::max(),
                                "cache update mapping payload row exceeds int32 range");
        // The first column identifies this payload's row, not a manager's group id.
        *ctx.kv_cache_update_mapping++ = GroupBlockIdPair{static_cast<GroupIdType>(row), mapping.src, mapping.dst};
        if (ctx.kv_cache_copy_token_lengths) {
            *ctx.kv_cache_copy_token_lengths++ = use_live_lengths ? mapping.valid_tokens : 0;
        }
    }
}

torch::Tensor buildLmOutputIndexesOnCuda(const GptModelInputs& model_input, const StreamGroups& stream_groups) {
    const auto total_batch_size         = static_cast<int64_t>(stream_groups.totalModelBatchSize());
    const auto total_decode_batch_size  = static_cast<int64_t>(stream_groups.totalDecodeBatchSize());
    const auto total_context_batch_size = total_batch_size - total_decode_batch_size;
    auto       cuda_i32                 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);

    if (total_batch_size == 0) {
        return torch::empty({0}, cuda_i32);
    }

    std::vector<torch::Tensor> parts;
    parts.reserve(2);

    if (total_decode_batch_size > 0) {
        parts.push_back(torch::arange(0, total_decode_batch_size, cuda_i32));
    }

    if (total_context_batch_size > 0) {
        auto context_input_lengths =
            model_input.input_lengths
                .narrow(/*dim=*/0, /*start=*/total_decode_batch_size, /*length=*/total_context_batch_size)
                .to(cuda_i32);
        auto context_indexes = context_input_lengths.cumsum(/*dim=*/0).to(torch::kInt32)
                               + static_cast<int64_t>(total_decode_batch_size - 1);
        parts.push_back(context_indexes);
    }

    if (parts.size() == 1) {
        return parts.front().contiguous();
    }
    return torch::cat(parts, /*dim=*/0).contiguous();
}

torch::Tensor buildLmOutputIndexesOnHost(const GptModelInputs& model_input, const StreamGroups& stream_groups) {
    const auto total_batch_size         = static_cast<int64_t>(stream_groups.totalModelBatchSize());
    const auto total_decode_batch_size  = static_cast<int64_t>(stream_groups.totalDecodeBatchSize());
    const auto total_context_batch_size = total_batch_size - total_decode_batch_size;
    auto       indexes = torch::empty({total_batch_size}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
    auto*      dst     = indexes.data_ptr<int32_t>();
    for (int64_t i = 0; i < total_decode_batch_size; ++i) {
        dst[i] = static_cast<int32_t>(i);
    }
    if (total_context_batch_size > 0) {
        auto        input_lengths = model_input.input_lengths.is_cuda() ? model_input.input_lengths.cpu().contiguous() :
                                                                          model_input.input_lengths.contiguous();
        const auto* lengths       = input_lengths.data_ptr<int32_t>();
        int32_t     offset        = static_cast<int32_t>(total_decode_batch_size);
        for (int64_t i = 0; i < total_context_batch_size; ++i) {
            offset += lengths[total_decode_batch_size + i];
            dst[total_decode_batch_size + i] = offset - 1;
        }
    }
    return indexes;
}

torch::Tensor publishInt32ToCuda(const torch::Tensor& tensor, TensorHolder& host_holder) {
    if (!tensor.defined()) {
        return tensor;
    }
    auto cuda_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    if (tensor.is_cuda() && tensor.scalar_type() == torch::kInt32) {
        return tensor;
    }
    if (tensor.numel() == 0) {
        return torch::empty(tensor.sizes(), cuda_i32);
    }
    host_holder.hold_host(tensor);
    return tensor.to(cuda_i32, /*non_blocking=*/true);
}

void publishModelInputCoreTensorsToCuda(GptModelInputs& model_input, TensorHolder& host_holder,
                                      bool publish_page_tables) {
    // TODO(async): stream state is still gathered through CPU pointers above.
    // Publish only device tensors at the model boundary.
    RTP_LLM_PROFILE_SCOPE("normal_engine.model_input_gatherer.publish_core_tensors_to_cuda");
    const std::array<torch::Tensor*, 4> fields = {&model_input.combo_tokens,
                                                  &model_input.input_lengths,
                                                  &model_input.sequence_lengths,
                                                  &model_input.prefix_lengths};
    std::array<int64_t, 4>              offsets{};
    int64_t                             total = 0;
    int                                 count = 0;
    for (size_t i = 0; i < fields.size(); ++i) {
        const auto& tensor = *fields[i];
        if (tensor.defined() && tensor.device().is_cpu() && tensor.scalar_type() == torch::kInt32
            && tensor.is_contiguous() && tensor.numel() > 0) {
            total      = (total + 3) / 4 * 4;  // Preserve 16-byte alignment for every device view.
            offsets[i] = total;
            total += tensor.numel();
            ++count;
        } else {
            offsets[i] = -1;
        }
    }
    if (count > 1) {
        auto packed = torch::empty({total}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
        for (size_t i = 0; i < fields.size(); ++i) {
            if (offsets[i] >= 0) {
                std::memcpy(packed.data_ptr<int32_t>() + offsets[i],
                            fields[i]->data_ptr<int32_t>(),
                            fields[i]->numel() * sizeof(int32_t));
            }
        }
        auto device = publishInt32ToCuda(packed, host_holder);
        for (size_t i = 0; i < fields.size(); ++i) {
            if (offsets[i] >= 0) {
                *fields[i] = device.narrow(0, offsets[i], fields[i]->numel()).view(fields[i]->sizes());
            }
        }
    }
    model_input.combo_tokens     = publishInt32ToCuda(model_input.combo_tokens, host_holder);
    model_input.input_lengths    = publishInt32ToCuda(model_input.input_lengths, host_holder);
    model_input.sequence_lengths = publishInt32ToCuda(model_input.sequence_lengths, host_holder);
    model_input.prefix_lengths   = publishInt32ToCuda(model_input.prefix_lengths, host_holder);
    // Publish the physical/kernel page-table pair together. Hybrid models
    // consume both views, and the speculative async path snapshots the pair
    // atomically for the next round. This also replaces the former per-group
    // tensorHoldHostAndToCuda copies in PyWrappedModel.
    if (publish_page_tables) {
        model_input.kv_cache_block_id        = publishInt32ToCuda(model_input.kv_cache_block_id, host_holder);
        model_input.kv_cache_kernel_block_id = publishInt32ToCuda(model_input.kv_cache_kernel_block_id, host_holder);
    }
}

}  // anonymous namespace

NormalModelInputGatherer::NormalModelInputGatherer(const NormalModelInputGathererConfig& config): config_(config) {}

StreamGroups::NormalDeviceStates
NormalModelInputGatherer::prepareDeviceStateInputs(const std::list<GenerateStreamPtr>& streams) const {
    if (!deviceInputEnabled() || streams.empty()) {
        return {};
    }
    const bool needs_positions = needsGatherPositions(config_);
    const size_t position_factor = config_.mm_position_ids_style == PositionIdsStyle::MROPE ? 3 : 1;
    if (needs_positions
        && (config_.position_id_len_factor != position_factor
            || (config_.mm_position_ids_style != PositionIdsStyle::DEFAULT
                && config_.mm_position_ids_style != PositionIdsStyle::MMWITHTAG
                && config_.mm_position_ids_style != PositionIdsStyle::MROPE))) {
        return {};
    }

    StreamGroups::NormalDeviceStates states;
    for (const auto& stream : streams) {
        // These checks use immutable configuration or published state. In
        // particular, currentBatchSize() and seqLength() belong to the worker
        // until NormalExecutor joins it before sampling.
        if (stream->isContextStream() || stream->hasMtpCacheSnapshot() || stream->hasNumBeams()
            || stream->maxBatchSize() != 1) {
            return {};
        }
        auto       state        = stream->getNormalAsyncDeviceState();
        const auto valid_scalar = [](const torch::Tensor& tensor) {
            return tensor.defined() && tensor.is_cuda() && tensor.scalar_type() == torch::kInt32 && tensor.numel() == 1;
        };
        if (state.epoch == 0 || state.next_real_seq_len <= 0 || state.kv_cache_update_pending
            || !valid_scalar(state.last_sample_token_gpu) || !valid_scalar(state.next_seq_len_gpu)
            || state.last_sample_token_gpu.device() != state.next_seq_len_gpu.device()) {
            return {};
        }
        if (config_.has_engram
            && (!state.engram_token_window_gpu.defined() || !state.engram_token_window_gpu.is_cuda()
                || state.engram_token_window_gpu.scalar_type() != torch::kInt32
                || state.engram_token_window_gpu.dim() != 2 || state.engram_token_window_gpu.size(0) != 1
                || state.engram_token_window_gpu.size(1) != 4
                || state.engram_token_window_gpu.device() != state.last_sample_token_gpu.device())) {
            return {};
        }
        for (const auto& processor : stream->getAllLogitsProcessorPtr()) {
            if (processor && processor->isStateful() && !processor->supportsNormalAsyncDeviceState()
                && stream->hasPendingAsyncBookkeeping()) {
                return {};
            }
        }
        torch::Tensor anchor;
        if (needs_positions) {
            // The prompt anchor is immutable after prefill/PD handoff. Only
            // the length advances; validate the anchor before admitting async
            // gather, where the legacy helper cannot repair missing metadata.
            anchor = stream->getContextPositionIds();
            if (!anchor.defined() || !anchor.device().is_cpu() || anchor.scalar_type() != torch::kInt32
                || !anchor.is_contiguous() || anchor.numel() == 0 || anchor.numel() % position_factor != 0
                || anchor.numel() / position_factor > state.next_real_seq_len) {
                return {};
            }
        }
        states.emplace(stream.get(), StreamGroups::NormalDeviceInput{std::move(state), std::move(anchor)});
    }
    return states;
}

GptModelInputs NormalModelInputGatherer::allocateModelInputBuffers(const StreamGroups& stream_groups) const {
    const size_t current_tokens_size      = stream_groups.modelExecuteTokenSize();
    const size_t total_batch_size         = stream_groups.totalModelBatchSize();
    const size_t total_decode_batch_size  = stream_groups.totalDecodeBatchSize();
    const size_t total_context_batch_size = stream_groups.totalContextBatchSize();
    const size_t total_block_copy_num     = stream_groups.totalBlockUpdateCopyNum();
    const size_t max_blocks_num           = blockTableWidth(stream_groups, config_.kv_cache_group_tags, false);
    const size_t kernel_width             = blockTableWidth(stream_groups, config_.kv_cache_group_tags, true);
    const size_t max_cache_keys_num       = std::max(max_blocks_num, stream_groups.maxCacheKeysNum());
    const size_t multimodal_features_len  = stream_groups.mmFeaturesLen();
    const bool   has_multimodal_input     = hasMultimodalContextInput(config_, stream_groups);
    const bool   need_cal_position_id = needsGatherPositions(config_);
    const bool needs_custom_output_indexes =
        std::any_of(stream_groups.contextStreams().begin(),
                    stream_groups.contextStreams().end(),
                    [](const auto& stream) { return stream->generateInput()->custom_output_token_position >= 0; });

    static const auto pinned_i32  = torch::TensorOptions(torch::kInt32).pinned_memory(true);
    static const auto pinned_i64  = torch::TensorOptions(torch::kInt64).pinned_memory(true);
    static const auto pinned_bool = torch::TensorOptions(torch::kBool).pinned_memory(true);

    GptModelInputs model_input;
    model_input.combo_tokens = torch::empty({(int64_t)current_tokens_size}, pinned_i32);
    if (config_.has_engram) {
        model_input.engram_token_windows = torch::full({(int64_t)current_tokens_size, 4}, -1, pinned_i32);
    }
    model_input.input_lengths    = torch::empty({(int64_t)total_batch_size}, pinned_i32);
    model_input.sequence_lengths = torch::empty({(int64_t)total_decode_batch_size}, pinned_i32);
    model_input.prefix_lengths   = torch::empty({(int64_t)total_context_batch_size}, pinned_i32);
    model_input.cache_store_publish_start_tokens =
        torch::empty({(int64_t)total_context_batch_size}, pinned_i32);
    if (config_.role_type == RoleType::PREFILL) {
        model_input.p2p_final_prefill = torch::empty({(int64_t)total_context_batch_size}, pinned_bool);
    }
    if (needs_custom_output_indexes) {
        model_input.custom_output_indexes = torch::empty({(int64_t)total_context_batch_size}, pinned_i64);
    }
    model_input.request_id            = torch::empty({(int64_t)total_context_batch_size}, pinned_i64);
    model_input.request_pd_separation = torch::empty({(int64_t)total_context_batch_size}, pinned_bool);
    // Per-context-request absolute business deadline (ms since epoch). Used by
    // P2P prefill to set ComputedLayerCacheBuffer lifetime aligned with the
    // request's own deadline. INT64_MAX denotes an absent business deadline;
    // P2P workers reject that value because layer publication requires a finite deadline.
    model_input.request_deadline_ms = torch::empty({(int64_t)total_context_batch_size}, pinned_i64);

    if (max_blocks_num || kernel_width) {
        model_input.kv_cache_kernel_block_id = torch::zeros(
            {(int64_t)config_.kv_cache_group_nums, (int64_t)total_batch_size, (int64_t)kernel_width}, pinned_i32);
        model_input.kv_cache_block_id = torch::zeros(
            {(int64_t)config_.kv_cache_group_nums, (int64_t)total_batch_size, (int64_t)max_blocks_num}, pinned_i32);
    }
    if (max_blocks_num || kernel_width || max_cache_keys_num) {
        // CP-sharded group block tables can be narrower than the global cache-key
        // namespace. Keep cache_keys independently sized so PD writer and reader
        // derive identical keys from the complete token sequence.
        model_input.cache_keys =
            torch::zeros({(int64_t)total_context_batch_size, (int64_t)max_cache_keys_num}, pinned_i64);
    }
    if (config_.kv_cache_group_nums > 0) {
        model_input.kv_cache_group_types = torch::empty({(int64_t)config_.kv_cache_group_nums}, pinned_i32);
    }
    if (total_block_copy_num > 0) {
        model_input.kv_cache_update_mapping     = torch::empty({(int64_t)total_block_copy_num, 3}, pinned_i32);
        model_input.kv_cache_copy_token_lengths = torch::empty({(int64_t)total_block_copy_num}, pinned_i32);
    }

    if (need_cal_position_id) {
        model_input.combo_position_ids =
            torch::empty({(int64_t)(current_tokens_size * config_.position_id_len_factor)}, pinned_i32);
    }
    if (has_multimodal_input) {
        model_input.text_tokens_mask  = torch::empty({(int64_t)current_tokens_size}, pinned_i32);
        model_input.mm_features_locs  = torch::empty({(int64_t)multimodal_features_len}, pinned_i32);
        model_input.mm_features_spans = torch::empty({(int64_t)multimodal_features_len, 3}, pinned_i64);
    }

    model_input.kv_block_stride_bytes     = config_.block_stride_bytes;
    model_input.kv_scale_stride_bytes     = config_.scale_stride_bytes;
    model_input.seq_size_per_block        = config_.seq_size_per_block;
    model_input.kernel_seq_size_per_block = config_.kernel_seq_size_per_block;
    model_input.pd_separation             = config_.role_type == RoleType::PREFILL;
    model_input.warmup                    = config_.warm_up;
    model_input.use_opaque_kv_cache_store = config_.use_opaque_kv_cache_store;
    model_input.is_fake_stream            = stream_groups.isFakeStream();

    return model_input;
}

void NormalModelInputGatherer::initializeKvCacheMetadata(GptModelInputs& model_input) const {
    RTP_LLM_CHECK_WITH_INFO(config_.kv_cache_group_tags.size() == config_.kv_cache_group_nums
                                && config_.kv_cache_group_types.size() == config_.kv_cache_group_nums,
                            "cache group tag/type counts must match configured group count");
    std::unordered_set<std::string> seen;
    for (const auto& tag : config_.kv_cache_group_tags) {
        RTP_LLM_CHECK_WITH_INFO(!tag.empty() && seen.insert(tag).second,
                                "cache group tags must be non-empty and unique: tag=%s",
                                tag.c_str());
    }
    model_input.kv_cache_group_tags = config_.kv_cache_group_tags;
    if (config_.kv_cache_group_nums > 0) {
        RTP_LLM_CHECK_WITH_INFO(model_input.kv_cache_group_types.defined(),
                                "cache group types must be allocated for configured groups");
        auto* dst = model_input.kv_cache_group_types.data_ptr<int32_t>();
        for (size_t g = 0; g < config_.kv_cache_group_nums; ++g) {
            dst[g] = static_cast<int32_t>(config_.kv_cache_group_types[g]);
        }
    }
}

absl::Status NormalModelInputGatherer::processDecodeStreams(GptModelInputs&     model_input,
                                                            const StreamGroups& stream_groups) const {
    RTP_LLM_PROFILE_SCOPE("normal_engine.model_input_gatherer.process_decode_streams");
    auto ctx = createGatherContext(config_, model_input, stream_groups, GatherContextMode::DECODE);

    // Snapshot device states captured at batch selection keep MRoPE anchors
    // and recorded lengths coherent across async steps. A StreamGroups built
    // without snapshots (direct construction, e.g. unit tests) keeps main's
    // live-state contract: read each stream's published device state under
    // the same environment and batch-shape gates.
    const bool has_normal_snapshot = stream_groups.hasNormalDeviceStates();
    bool       use_normal_device_state = has_normal_snapshot;
    if (!has_normal_snapshot) {
        use_normal_device_state = deviceInputEnabled() && stream_groups.totalContextBatchSize() == 0
                                  && stream_groups.totalDecodeBatchSize() > 0 && !ctx.need_cal_position_id;
        if (use_normal_device_state) {
            for (const auto& stream : stream_groups.decodeStreams()) {
                if (stream->hasMtpCacheSnapshot()) {
                    use_normal_device_state = false;
                    break;
                }
                const auto& state = stream->getNormalAsyncDeviceState();
                if (stream->currentBatchSize() != 1 || !state.last_sample_token_gpu.defined()
                    || !state.last_sample_token_gpu.is_cuda() || !state.next_seq_len_gpu.defined()
                    || !state.next_seq_len_gpu.is_cuda()
                    || (config_.has_engram && !state.engram_token_window_gpu.defined())) {
                    use_normal_device_state = false;
                    break;
                }
            }
        }
    }
    std::vector<torch::Tensor> normal_engram_windows_gpu;
    std::vector<torch::Tensor> normal_combo_tokens_gpu;
    std::vector<torch::Tensor> normal_sequence_lengths_gpu;
    if (use_normal_device_state) {
        normal_combo_tokens_gpu.reserve(stream_groups.totalDecodeBatchSize());
        normal_sequence_lengths_gpu.reserve(stream_groups.totalDecodeBatchSize());
    }

    for (const auto& stream : stream_groups.decodeStreams()) {
        model_input.need_all_logits        = model_input.need_all_logits || stream->calculateLoss();
        model_input.need_all_hidden_states = model_input.need_all_hidden_states || stream->needReturnHiddenStates();
        const bool use_mtp_cache_snapshot  = stream->hasMtpCacheSnapshot();
        if (config_.has_engram && !use_mtp_cache_snapshot && !use_normal_device_state) {
            stream->waitPendingAsyncBookkeeping();
        }
        const auto current_batch_size      =
            use_mtp_cache_snapshot || use_normal_device_state ? 1 : stream->currentBatchSize();
        if (use_mtp_cache_snapshot) {
            RTP_LLM_CHECK_WITH_INFO(stream->maxBatchSize() == 1 && !stream->hasNumBeams(),
                                    "MTP cache snapshots require one non-beam sequence per stream, stream=%ld",
                                    stream->streamId());
        }
        // kvCache() validates the complete batch. Borrow once per stream so
        // visiting N beam rows does not repeat that O(N) validation N times.
        const BatchKVCacheResource* kv_cache = nullptr;
        if (!use_mtp_cache_snapshot) {
            kv_cache = &stream->kvCache();
            RTP_LLM_LOG_DEBUG("decode kv_cache: %s", kv_cache->debugString().c_str());
            RTP_LLM_LOG_DEBUG("decode stream: %s", stream->debugString().c_str());
        }

        for (auto i = 0; i < current_batch_size; ++i) {
            model_input.trace_ids.push_back(stream->traceId());
            if (use_mtp_cache_snapshot) {
                // MtpBatchStreamProcessor replaces every model-semantic field
                // below from the immutable per-round device state. Populate
                // only shape-safe sentinels here; reading token history,
                // seqLength or MRoPE state would race the prior worker.
                ctx.merged_tokens[ctx.batch_idx]    = 0;
                ctx.input_lengths[ctx.batch_idx]    = 1;
                ctx.sequence_lengths[ctx.batch_idx] = 0;
                if (ctx.need_cal_position_id) {
                    std::fill_n(ctx.combo_position_ids + ctx.batch_idx * config_.position_id_len_factor,
                                config_.position_id_len_factor,
                                0);
                }
            } else if (use_normal_device_state) {
                // Snapshot states captured at batch selection keep MRoPE
                // anchors coherent; a snapshot-less StreamGroups reads the
                // stream's live published state (the gate above keeps that
                // fallback decode-only without position ids).
                const StreamGroups::NormalDeviceInput* snapshot =
                    has_normal_snapshot ? &stream_groups.normalDeviceInput(stream) : nullptr;
                const auto&             state = snapshot != nullptr ? snapshot->state : stream->getNormalAsyncDeviceState();
                static std::atomic<int> debug_log_budget{200};
                if (asyncDebugEnabled() && stream->hasPendingAsyncBookkeeping()
                    && debug_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
                    RTP_LLM_LOG_WARNING("[async-debug] gather decode snapshot: stream=%ld epoch=%lu "
                                        "state_next_real=%d batch_idx=%d",
                                        stream->streamId(),
                                        state.epoch,
                                        state.next_real_seq_len,
                                        ctx.batch_idx);
                }
                normal_combo_tokens_gpu.push_back(state.last_sample_token_gpu.reshape({1}));
                if (config_.has_engram) {
                    normal_engram_windows_gpu.push_back(state.engram_token_window_gpu);
                }
                normal_sequence_lengths_gpu.push_back((state.next_seq_len_gpu - 1).to(torch::kInt32).reshape({1}));
                ctx.input_lengths[ctx.batch_idx] = stream->inputLength();
                if (model_input.record_lengths) {
                    // A missing CPU mirror invalidates recording only. Live seqLength()
                    // can lag async bookkeeping, so do not use it as a fallback.
                    model_input.record_lengths->q_tokens[ctx.batch_idx] = 1;
                    model_input.record_lengths->kv_tokens_before[ctx.batch_idx] =
                        state.next_real_seq_len > 0 ? state.next_real_seq_len - 1 : -1;
                }
                if (ctx.need_cal_position_id) {
                    // L includes the token sampled in the previous forward.
                    // Both sequence_lengths=L-1 and position IDs describe that
                    // token, even while CPU token history still has length L-1.
                    // Compute just 1/3 integers from the host mirror; no D2H.
                    // needsGatherPositions is the single gate that admits this
                    // device state with a valid anchor; a divergent gate would
                    // feed an undefined anchor here, so fail loudly instead.
                    // (The snapshot-less fallback never enables positions.)
                    if (snapshot == nullptr || !snapshot->context_position_ids.defined()) {
                        return absl::InternalError(
                            "async device state lacks context_position_ids while the gather needs positions");
                    }
                    PositionIdsGenerator::generateNextPositionId(ctx.combo_position_ids
                                                                     + ctx.batch_idx * config_.position_id_len_factor,
                                                                 state.next_real_seq_len,
                                                                 config_.mm_position_ids_style,
                                                                 snapshot->context_position_ids);
                }
            } else {
                auto currentTokens = stream->currentExecuteTokens(i);
                RETURN_IF_STATUS_ERROR(validateEmbeddingIdRanges(
                    stream->streamId(), currentTokens.data(), nullptr, nullptr, 0, 1, ctx.input_vocab_size, 0));
                ctx.merged_tokens[ctx.batch_idx]    = currentTokens[0];
                ctx.input_lengths[ctx.batch_idx]    = stream->inputLength();
                ctx.sequence_lengths[ctx.batch_idx] = stream->seqLength() - 1;
                if (config_.has_engram) {
                    fillEngramTokenWindows(stream->getCompleteTokenIds()->data(i),
                                           stream->seqLength(),
                                           stream->seqLength() - 1,
                                           1,
                                           model_input.engram_token_windows.data_ptr<int32_t>() + ctx.batch_idx * 4);
                }
                if (model_input.record_lengths) {
                    model_input.record_lengths->q_tokens[ctx.batch_idx]         = 1;
                    model_input.record_lengths->kv_tokens_before[ctx.batch_idx] = ctx.sequence_lengths[ctx.batch_idx];
                }
                if (ctx.need_cal_position_id) {
                    stream->generateNextPositionId(ctx.combo_position_ids
                                                   + ctx.batch_idx * config_.position_id_len_factor);
                }
            }
            // MTP may intentionally overlap this gather with the previous
            // worker's host-side linear-cache swaps.  In that case the row is
            // filled from the immutable device snapshot by
            // MtpBatchStreamProcessor after this generic gather completes.
            // Leave both host tables zeroed here instead of racing the mutable
            // BlockIds vectors.
            if (!use_mtp_cache_snapshot) {
                copyKvCacheBlocksToModelInput(model_input, stream, *kv_cache, i, ctx.batch_idx);
            }
            ctx.batch_idx += 1;
        }
        if (!has_normal_snapshot) {
            addCacheUpdateCopy(ctx,
                               stream->streamCacheResource().getKVBlockUpdateMapping(),
                               model_input.kv_cache_group_tags,
                               /*use_live_lengths=*/true);
            stream->step();
        }
        // Normal snapshots exclude remapping. Their worker may still clear
        // the mapping and read iter_count, so NormalExecutor advances step()
        // only after its pre-sampler join. MTP retains its existing contract.
    }

    if (use_normal_device_state) {
        if (config_.has_engram) {
            model_input.engram_token_windows = torch::cat(normal_engram_windows_gpu, 0);
        }
        model_input.combo_tokens     = torch::cat(normal_combo_tokens_gpu, 0).to(torch::kInt32);
        model_input.sequence_lengths = torch::cat(normal_sequence_lengths_gpu, 0).to(torch::kInt32);
    }
    return absl::OkStatus();
}

absl::Status NormalModelInputGatherer::processContextStreams(GptModelInputs&     model_input,
                                                             const StreamGroups& stream_groups,
                                                             TensorHolder&       host_holder) const {
    RTP_LLM_PROFILE_SCOPE("normal_engine.model_input_gatherer.process_context_streams");
    std::vector<torch::Tensor> gathered_mm_features;
    std::vector<torch::Tensor> gathered_mm_extra_input;
    const auto                 context_batch_size = static_cast<int64_t>(stream_groups.totalContextBatchSize());
    auto                       prefix_lengths_host =
        torch::empty({context_batch_size}, torch::TensorOptions(torch::kInt32).pinned_memory(true));
    auto ctx                = createGatherContext(config_, model_input, stream_groups, GatherContextMode::CONTEXT);
    ctx.prefix_lengths_host = prefix_lengths_host.data_ptr<int32_t>();
    int custom_output_count = 0;
    if (config_.enable_model_inputs_log && context_batch_size > 0 && !model_input.is_fake_stream) {
        model_input.all_input_token_ids.emplace();
        model_input.all_input_token_ids->reserve(context_batch_size);
        model_input.request_is_multimodal.emplace();
        model_input.request_is_multimodal->reserve(context_batch_size);
    }

    for (const auto& stream : stream_groups.contextStreams()) {
        model_input.need_all_logits =
            model_input.need_all_logits || stream->calculateLoss() || stream->returnPromptLogits();
        model_input.need_all_hidden_states = model_input.need_all_hidden_states || stream->needReturnHiddenStates();
        auto  current_batch_size           = stream->currentBatchSize();
        auto& kv_cache                     = *stream->kvCachePtr();
        if (config_.enable_detail_log) {
            RTP_LLM_LOG_DEBUG("context kv_cache: %s", kv_cache.debugString().c_str());
            RTP_LLM_LOG_DEBUG("context stream: %s", stream->debugString().c_str());
        } else {
            RTP_LLM_LOG_TRACE("context kv_cache: %s", kv_cache.debugString().c_str());
            RTP_LLM_LOG_TRACE("context stream: %s", stream->debugString().c_str());
        }

        for (auto i = 0; i < current_batch_size; ++i) {
            const auto prefill_batch_idx = ctx.batch_idx - ctx.total_decode_batch_size;
            model_input.trace_ids.push_back(stream->traceId());
            auto             input_tokens = stream->currentExecuteTokens(i);
            std::vector<int> input_masks;
            const int        position = stream->generateInput()->custom_output_token_position;
            // Return sequences occupy separate context rows; preserve one selected
            // index per sequence in the same order consumed by output dispatch.
            if (model_input.custom_output_indexes.defined() && position >= stream->prefixLength()) {
                model_input.custom_output_indexes.data_ptr<int64_t>()[custom_output_count++] =
                    ctx.token_idx + position - stream->prefixLength();
            }
            if (config_.has_engram) {
                fillEngramTokenWindows(stream->getCompleteTokenIds()->data(i),
                                       stream->seqLength(),
                                       stream->prefixLength(),
                                       input_tokens.size(),
                                       model_input.engram_token_windows.data_ptr<int32_t>() + ctx.token_idx * 4);
            }
            if (model_input.all_input_token_ids) {
                const auto full_length = std::max(stream->inputLength(), stream->seqLength());
                model_input.all_input_token_ids->push_back(
                    stream->completeTokenIds().select(0, i).narrow(0, 0, full_length).clone());
                const auto& original = *stream->generateInput();
                model_input.request_is_multimodal->push_back(
                    (original.multimodal_inputs && !original.multimodal_inputs->empty())
                    || (original.multimodal_features && !original.multimodal_features->empty())
                    || (original.mm_extra_input && !original.mm_extra_input->empty()));
            }

            RETURN_IF_STATUS_ERROR(
                validateMultimodalProducerContract(stream, input_tokens.size(), config_.is_multimodal, &input_masks));
            memcpy(ctx.merged_tokens + ctx.token_idx, input_tokens.data(), input_tokens.size() * sizeof(int));
            RETURN_IF_STATUS_ERROR(validateEmbeddingIdRanges(stream->streamId(),
                                                             input_tokens.data(),
                                                             nullptr,
                                                             input_masks.empty() ? nullptr : input_masks.data(),
                                                             static_cast<int>(input_masks.size()),
                                                             static_cast<int>(input_tokens.size()),
                                                             ctx.input_vocab_size,
                                                             0));

            ctx.input_lengths[ctx.batch_idx]           = input_tokens.size();
            ctx.prefix_lengths_host[prefill_batch_idx] = stream->prefixLength();
            model_input.cache_store_publish_start_tokens.data_ptr<int32_t>()[prefill_batch_idx] =
                stream->cacheStorePublishStartToken();
            if (model_input.p2p_final_prefill.defined()) {
                model_input.p2p_final_prefill.data_ptr<bool>()[prefill_batch_idx] = !stream->isMiddleChunk();
            }
            gatherMultimodalInputsForContextBatch(
                stream, input_masks, ctx, gathered_mm_features, gathered_mm_extra_input, host_holder);
            if (model_input.record_lengths) {
                model_input.record_lengths->q_tokens[ctx.batch_idx] = ctx.input_lengths[ctx.batch_idx];
                model_input.record_lengths->kv_tokens_before[ctx.batch_idx] =
                    ctx.prefix_lengths_host[prefill_batch_idx];
            }

            if (ctx.need_cal_position_id) {
                auto context_pos_ids = stream->generateContextPositionIds();
                int  begin_off       = stream->prefixLength() * config_.position_id_len_factor;
                int  copy_len        = stream->contextLength() * config_.position_id_len_factor;
                memcpy(ctx.combo_position_ids + ctx.token_idx * config_.position_id_len_factor,
                       context_pos_ids.data_ptr<int>() + begin_off,
                       copy_len * sizeof(int));
            }

            copyKvCacheBlocksToModelInput(model_input, stream, kv_cache, i, ctx.batch_idx);

            if (ctx.max_blocks_num && config_.role_type == RoleType::PREFILL && stream->hasCacheKeys()) {
                RTP_LLM_CHECK_WITH_INFO(static_cast<int64_t>(stream->cacheKeys(i).size())
                                            <= model_input.cache_keys.size(1),
                                        "cache_keys overflow: stream keys=%zu tensor width=%ld",
                                        stream->cacheKeys(i).size(),
                                        model_input.cache_keys.size(1));
                std::memcpy(model_input.cache_keys.data_ptr<int64_t>()
                                + prefill_batch_idx * model_input.cache_keys.size(1),
                            stream->cacheKeys(i).data(),
                            stream->cacheKeys(i).size() * sizeof(int64_t));
            }

            *(model_input.request_id.data_ptr<int64_t>() + prefill_batch_idx) = stream->streamId();
            *(reinterpret_cast<bool*>(model_input.request_pd_separation.data_ptr()) + prefill_batch_idx) =
                stream->queryPdSep();
            // deadlineMs() returns INT64_MAX when timeout_ms <= 0 (no deadline set).
            *(model_input.request_deadline_ms.data_ptr<int64_t>() + prefill_batch_idx) = stream->deadlineMs();

            ctx.batch_idx += 1;
            ctx.token_idx += input_tokens.size();
        }

        addCacheUpdateCopy(
            ctx, stream->streamCacheResource().getKVBlockUpdateMapping(), model_input.kv_cache_group_tags);
        stream->step();
    }

    RTP_LLM_CHECK_WITH_INFO(gathered_mm_features.size() == static_cast<size_t>(ctx.mm_feature_index),
                            "gathered multimodal feature count %zu != location count %d",
                            gathered_mm_features.size(),
                            ctx.mm_feature_index);
    if (config_.is_multimodal && ctx.mm_feature_index > 0) {
        model_input.multimodal_features = std::move(gathered_mm_features);
    } else if (ctx.has_multimodal_input && ctx.mm_feature_index == 0) {
        // All multimodal spans can be fully covered by the reused prefix. The
        // remaining context tail is plain text, so do not expose a mask-only
        // state to model consumers or unnecessarily disable CUDA graph replay.
        model_input.text_tokens_mask = torch::Tensor();
        model_input.mm_features_locs = torch::Tensor();
    }
    if (ctx.has_mm_extra_input && gathered_mm_extra_input.size() > 0) {
        model_input.mm_extra_input = std::move(gathered_mm_extra_input);
    }
    // mm_features_locs was over-allocated using raw stream->multimodalFeaturesLength();
    // slice down to the actual count written (post-reuse) so Python consumers see the
    // correct tensor size.
    if (ctx.has_multimodal_input && model_input.mm_features_locs.defined()
        && ctx.mm_feature_index < model_input.mm_features_locs.numel()) {
        model_input.mm_features_locs  = model_input.mm_features_locs.slice(0, 0, ctx.mm_feature_index);
        model_input.mm_features_spans = model_input.mm_features_spans.slice(0, 0, ctx.mm_feature_index);
    }
    // Keep the CPU producer's metadata until the final placement decision.
    // Prefill CP planning and cache publication both need these host lengths;
    // uploading them here would force a D2H read inside the model forward.
    model_input.prefix_lengths = prefix_lengths_host;
    if (model_input.custom_output_indexes.defined()) {
        model_input.custom_output_indexes = model_input.custom_output_indexes.narrow(0, 0, custom_output_count);
    }
    return absl::OkStatus();
}

absl::StatusOr<torch::Tensor> NormalModelInputGatherer::gatherKvCacheKernelBlockId(
    const StreamGroups& stream_groups, const std::vector<std::string>& group_tags, TensorHolder& host_holder) const {
    RTP_LLM_CHECK_WITH_INFO(group_tags.size() == config_.kv_cache_group_nums
                                && config_.kv_cache_group_tags.size() == config_.kv_cache_group_nums,
                            "kernel gather tag count must match configured group count");
    std::unordered_set<std::string> requested_tags;
    for (const auto& tag : group_tags) {
        RTP_LLM_CHECK_WITH_INFO(!tag.empty() && requested_tags.insert(tag).second,
                                "kernel gather tags must be non-empty and unique: tag=%s",
                                tag.c_str());
    }
    for (const auto& tag : config_.kv_cache_group_tags) {
        RTP_LLM_CHECK_WITH_INFO(
            requested_tags.erase(tag) == 1, "kernel gather tag set differs from configuration: tag=%s", tag.c_str());
    }
    const size_t total_batch_size = stream_groups.totalModelBatchSize();
    const size_t kernel_width     = blockTableWidth(stream_groups, group_tags, true);
    if (kernel_width == 0 || total_batch_size == 0) {
        return torch::Tensor{};
    }

    static const auto pinned_i32  = torch::TensorOptions(torch::kInt32).pinned_memory(true);
    auto              host_tensor = torch::zeros(
        {(int64_t)config_.kv_cache_group_nums, (int64_t)total_batch_size, (int64_t)kernel_width}, pinned_i32);

    const size_t per_batch_stride = kernel_width;
    int32_t*     dst_base         = host_tensor.data_ptr<int32_t>();

    auto fill_one_stream = [&](const GenerateStreamPtr& stream, int& batch_idx, bool decode) {
        if (decode && stream->hasMtpCacheSnapshot()) {
            ++batch_idx;
            return;
        }
        auto current_batch_size = stream->currentBatchSize();
        if (!ordinaryStreamHasBlockTable(stream)) {
            batch_idx += current_batch_size;
            return;
        }
        auto& kv_cache = *stream->kvCachePtr();
        RTP_LLM_CHECK_WITH_INFO(kv_cache.groupNums() == host_tensor.size(0) && batch_idx >= 0
                                    && static_cast<size_t>(batch_idx + current_batch_size) <= total_batch_size,
                                "kernel block table group or batch exceeds destination");
        for (int i = 0; i < current_batch_size; ++i) {
            for (size_t row = 0; row < group_tags.size(); ++row) {
                const auto& block_ids = kv_cache.cacheResource(i).blockIds(group_tags[row]);
                RTP_LLM_CHECK_WITH_INFO(block_ids.blocksNum() * block_ids.kernelBlocksPerKvBlock() <= per_batch_stride,
                                        "kernel block ids exceed destination row for tag=%s",
                                        group_tags[row].c_str());
                int32_t* dst = dst_base + (row * total_batch_size + static_cast<size_t>(batch_idx)) * per_batch_stride;
                if (!stream->streamCacheResource().copyChunkKernelBlocks(i, group_tags[row], dst)) {
                    const auto& kernel_blocks = block_ids.kernelBlocks();
                    std::memcpy(dst, kernel_blocks.data(), kernel_blocks.size() * sizeof(int32_t));
                }
            }
            batch_idx += 1;
        }
    };

    int batch_idx = 0;
    for (const auto& stream : stream_groups.decodeStreams()) {
        fill_one_stream(stream, batch_idx, true);
    }
    for (const auto& stream : stream_groups.contextStreams()) {
        fill_one_stream(stream, batch_idx, false);
    }

    auto device_tensor = publishInt32ToCuda(host_tensor, host_holder);
    batch_idx          = 0;
    for (const auto& stream : stream_groups.decodeStreams()) {
        const auto state = stream->getMtpAsyncDeviceState();
        if (GenerateStream::hasMtpCacheSnapshot(state)) {
            const auto& source = state.next_kv_cache_kernel_block_id_gpu;
            RTP_LLM_CHECK_WITH_INFO(source.defined() && source.is_cuda() && source.scalar_type() == torch::kInt32
                                        && source.dim() == 3,
                                    "MTP kernel snapshot must be a CUDA int32 [group,batch,blocks] tensor");
            RTP_LLM_CHECK_WITH_INFO(source.size(0) == device_tensor.size(0),
                                    "MTP kernel snapshot group count differs from gathered table");
            RTP_LLM_CHECK_WITH_INFO(source.size(2) <= device_tensor.size(2),
                                    "MTP kernel snapshot exceeds gathered table width");
            for (size_t row = 0; row < group_tags.size(); ++row) {
                const auto position =
                    std::find(config_.kv_cache_group_tags.begin(), config_.kv_cache_group_tags.end(), group_tags[row]);
                const auto source_row = std::distance(config_.kv_cache_group_tags.begin(), position);
                device_tensor.select(0, row)
                    .select(0, batch_idx)
                    .narrow(0, 0, source.size(2))
                    .copy_(source.select(0, source_row).select(0, 0), /*non_blocking=*/true);
            }
            ++batch_idx;
        } else {
            batch_idx += stream->currentBatchSize();
        }
    }
    return device_tensor;
}

absl::StatusOr<GptModelInputs> NormalModelInputGatherer::gather(const StreamGroups& stream_groups,
                                                                TensorHolder& host_holder, bool record_lengths,
                                                                bool defer_page_tables, bool defer_token_metadata) const {
    RTP_LLM_LOG_DEBUG(__PRETTY_FUNCTION__);
    RTP_LLM_LOG_DEBUG("context_streams size = %d, decode_streams size = %d",
                      stream_groups.contextStreams().size(),
                      stream_groups.decodeStreams().size());
    const auto& decode_streams  = stream_groups.decodeStreams();
    const auto& context_streams = stream_groups.contextStreams();

    // Only schedulable streams define the model execution mode. In particular,
    // an errored stream may be the first entry (or the only entry on a rank),
    // while its input is still retained below to keep TP collectives aligned.
    bool       has_execution_mode     = false;
    bool       prefill_only           = false;
    bool       mixed_execution_modes  = false;
    const auto capture_execution_mode = [&](const auto& streams) {
        for (const auto& stream : streams) {
            if (stream->hasError()) {
                continue;
            }
            const bool stream_prefill_only = isPrefillOnly(stream);
            if (!has_execution_mode) {
                has_execution_mode = true;
                prefill_only       = stream_prefill_only;
            } else if (prefill_only != stream_prefill_only) {
                mixed_execution_modes = true;
            }
        }
    };
    capture_execution_mode(decode_streams);
    capture_execution_mode(context_streams);
    if (mixed_execution_modes) {
        // Do not return before the executor's TP sync: non-root ranks can own an empty
        // stream list, so a rank-local early return would fork the collective sequence.
        // Mark every affected request instead; the gathered batch remains shape-valid
        // and any model output is ignored by the errored streams.
        const auto report_mixed_mode_error = [](const auto& streams) {
            for (const auto& stream : streams) {
                if (!stream->hasError()) {
                    stream->reportError(ErrorCode::INVALID_PARAMS, kMixedExecutionModeBatchError);
                }
            }
        };
        report_mixed_mode_error(decode_streams);
        report_mixed_mode_error(context_streams);
    }

    auto model_input                  = allocateModelInputBuffers(stream_groups);
    model_input.skip_lm_head          = prefill_only;
    const bool pure_context  = stream_groups.totalDecodeBatchSize() == 0 && stream_groups.totalContextBatchSize() > 0;

    // Decide once before TP sync, using every packed row, including an admitted peer whose RPC was
    // cancelled. The scheduled batch owns the streams through forward; RPC does not revoke their tokens.
    // Errored rows do not select skip_lm_head above, but must still fit the selected mode for capture.
    model_input.capture_hidden_states =
        config_.enable_hidden_state_capture && pure_context && !mixed_execution_modes && !model_input.is_fake_stream
        && std::all_of(context_streams.begin(), context_streams.end(), [prefill_only](const auto& stream) {
               return isPrefillOnly(stream) == prefill_only && stream->canExecuteReservedHiddenStateCapture();
           });
    if (!model_input.capture_hidden_states) {
        int64_t cancelled_requests = 0;
        const bool report_cancellation = config_.capture_metrics_reporter && config_.enable_hidden_state_capture
                                         && !config_.warm_up && !model_input.is_fake_stream;
        for (const auto& stream : context_streams) {
            // Count before cancelHiddenStateCapture consumes the reservation. Missing
            // reservations were rejected earlier; never recount them at this layer.
            if (report_cancellation && stream->hasHiddenStateCaptureReservation()) {
                ++cancelled_requests;
            }
            if (stream->generateConfig()->requiresHiddenStateCaptureAdmission() && !stream->hasError()) {
                // Preserve batch geometry and TP collective order, but never report
                // successful required prefill when this gather suppresses capture.
                stream->reportError(ErrorCode::EXECUTION_EXCEPTION,
                                    "required hidden-state capture was disabled by the gathered batch");
            }
            stream->cancelHiddenStateCapture();
        }
        if (cancelled_requests > 0) {
            RtpLLMHiddenStateCaptureMetricsCollector collector;
            collector.batch_cancelled_requests = cancelled_requests;
            config_.capture_metrics_reporter
                ->report<RtpLLMHiddenStateCaptureMetrics, RtpLLMHiddenStateCaptureMetricsCollector>(nullptr, &collector);
        }
    }
    if (record_lengths) {
        model_input.record_lengths.emplace();
        model_input.record_lengths->q_tokens.resize(stream_groups.totalModelBatchSize(), -1);
        model_input.record_lengths->kv_tokens_before.resize(stream_groups.totalModelBatchSize(), -1);
    }
    initializeKvCacheMetadata(model_input);
    RETURN_IF_STATUS_ERROR(processDecodeStreams(model_input, stream_groups));
    RETURN_IF_STATUS_ERROR(processContextStreams(model_input, stream_groups, host_holder));
    // Prefill starts from known host tokens, lengths and block tables. Preserve
    // that representation for CP planning and cache-store metadata; the model
    // publishes the device views asynchronously immediately before use. Decode
    // keeps its device-state contract, including mixed-batch compatibility.
    if (deviceInputEnabled() && stream_groups.totalDecodeBatchSize() > 0 && defer_token_metadata
        && !defer_page_tables) {
        model_input.kv_cache_block_id        = publishInt32ToCuda(model_input.kv_cache_block_id, host_holder);
        model_input.kv_cache_kernel_block_id = publishInt32ToCuda(model_input.kv_cache_kernel_block_id, host_holder);
    }
    if (deviceInputEnabled() && stream_groups.totalDecodeBatchSize() > 0 && !defer_token_metadata) {
        publishModelInputCoreTensorsToCuda(model_input, host_holder, !defer_page_tables);
        if (stream_groups.hasNormalDeviceStates()) {
            model_input.combo_position_ids = publishInt32ToCuda(model_input.combo_position_ids, host_holder);
        }
        model_input.lm_output_indexes = buildLmOutputIndexesOnCuda(model_input, stream_groups);
    } else {
        model_input.lm_output_indexes = buildLmOutputIndexesOnHost(model_input, stream_groups);
    }
    return model_input;
}

}  // namespace rtp_llm
