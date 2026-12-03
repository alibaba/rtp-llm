
#include <functional>
#include "rtp_llm/cpp/utils/TimeUtil.h"
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include <torch/python.h>
#include "absl/status/statusor.h"
#include "rtp_llm/cpp/multimodal_processor/CudaPinnedCopy.h"
#include "rtp_llm/cpp/multimodal_processor/FeatureHashOp.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalTokenUtils.h"
#include "rtp_llm/cpp/pybind/PyUtils.h"
#include "rtp_llm/cpp/multimodal_processor/MultimodalProcessor.h"
#if USING_CUDA
#include <c10/cuda/CUDAStream.h>
#endif

namespace py = pybind11;

namespace rtp_llm {

namespace {

constexpr int32_t kGlmLoopVisionLayout = -54540054;

bool isNativeVisionLayout(const torch::Tensor& tensor) {
    return tensor.defined() && tensor.device().is_cpu() && tensor.scalar_type() == torch::kInt32
           && tensor.dim() == 1 && tensor.numel() >= 4 && tensor.data_ptr<int32_t>()[0] == kGlmLoopVisionLayout;
}

bool matchesPositionGrid(const torch::Tensor& tensor, const MultimodalPositionGrid& grid, int32_t length) {
    if (!grid.matchesLength(length) || !tensor.defined() || !tensor.device().is_cpu()
        || tensor.scalar_type() != torch::kInt32 || tensor.dim() != 2 || tensor.size(0) != length
        || tensor.size(1) != 3) {
        return false;
    }
    const auto contiguous = tensor.contiguous();
    const auto* positions = contiguous.data_ptr<int32_t>();
    for (int64_t row = 0; row < length; ++row) {
        if (positions[3 * row] != 0 || positions[3 * row + 1] != row / grid.width
            || positions[3 * row + 2] != row % grid.width) {
            return false;
        }
    }
    return true;
}

ErrorInfo pinMultimodalTensors(std::vector<torch::Tensor>& tensors, const char* tensor_name) {
#if USING_CUDA
    try {
        for (auto& tensor : tensors) {
            if (!tensor.defined() || tensor.is_pinned()) {
                continue;
            }
            if (tensor.is_cuda()) {
                // Keep the existing producer/consumer ordering. Only the D2H
                // itself moves to a dedicated stream after that dependency.
                const auto producer = c10::cuda::getCurrentCUDAStream(tensor.get_device());
                tensor = copyCudaTensorToPinnedHost(tensor, producer);
            } else {
                tensor = tensor.pin_memory();
            }
        }
    } catch (const std::exception& e) {
        return ErrorInfo(ErrorCode::MM_PROCESS_ERROR,
                         std::string("failed to move multimodal ") + tensor_name + " to pinned CPU: " + e.what());
    }
#else
    (void)tensors;
    (void)tensor_name;
#endif
    return ErrorInfo::OkStatus();
}

}  // namespace

ErrorInfo MultimodalProcessor::getFeatureHash(int32_t* token_ids, const torch::Tensor& mm_emb) {
    try {
        auto hashes = getMultimodalFeatureHash(mm_emb);
        memcpy(token_ids, hashes.data_ptr<int32_t>(), hashes.nbytes());
    } catch (const std::exception& error) {
        return ErrorInfo(ErrorCode::MM_PROCESS_ERROR, error.what());
    }
    return ErrorInfo::OkStatus();
}

ErrorResult<ExpandedOutput>
MultimodalProcessor::expandTokenIds(const std::vector<torch::Tensor>&                mm_embedding,
                                    const torch::Tensor&                             token_ids,
                                    const std::vector<rtp_llm::MultimodalInput>      mm_inputs,
                                    torch::Tensor                                    token_type_ids,
                                    const std::optional<std::vector<torch::Tensor>>& feature_hashes) {
    if (mm_embedding.size() == 0) {
        return ExpandedOutput(token_ids, token_type_ids);
    }

    assert(token_ids.dim() == 1);
    int              expanded_len = token_ids.size(0);
    std::vector<int> embed_len    = {};
    CHECK_AND_RETURN_REF(locs, getMultimodalTags(token_ids));
    torch::Tensor expanded_token_type_ids;
    int           mm_num = mm_embedding.size();
    if (feature_hashes.has_value() && feature_hashes->size() != mm_embedding.size()) {
        return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "multimodal feature hash segment count mismatch");
    }
    if (locs.size() != mm_num) {
        std::stringstream exception_str;
        exception_str << "number of multimodal tags and multimodal input not matched, expect " << locs.size()
                      << ", get " << mm_num;
        return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, exception_str.str());
    }
    for (int i = 0; i < mm_num; i++) {
        expanded_len += mm_embedding[i].sizes()[0] - locs[i].second + locs[i].first;
    }

    auto expanded_ids = torch::empty({(int64_t)expanded_len}, torch::kInt32);
    auto token_masks  = torch::empty({(int64_t)expanded_len}, torch::kInt32);
    auto new_locs     = torch::empty({(int64_t)mm_num}, torch::kInt32);
    memset(expanded_ids.data_ptr(), -1, expanded_ids.nbytes());
    std::fill(token_masks.data_ptr<int32_t>(), token_masks.data_ptr<int32_t>() + token_masks.numel(), 1);
    if (token_type_ids.defined()) {
        expanded_token_type_ids = torch::empty({(int64_t)expanded_len}, torch::kInt32);
        std::fill(expanded_token_type_ids.data_ptr<int32_t>(),
                  expanded_token_type_ids.data_ptr<int32_t>() + expanded_token_type_ids.numel(),
                  0);
    }
    int new_loc_idx = 0, old_loc_idx = 0;
    for (int i = 0; i < mm_num; i++) {
        auto& loc      = locs[i];
        int   copy_len = loc.first - old_loc_idx;
        memcpy(expanded_ids.data_ptr<int32_t>() + new_loc_idx,
               token_ids.data_ptr<int32_t>() + old_loc_idx,
               sizeof(int32_t) * copy_len);
        memset(
            token_masks.data_ptr<int32_t>() + new_loc_idx + copy_len, 0, mm_embedding[i].sizes()[0] * sizeof(int32_t));
        if (token_type_ids.defined()) {
            memcpy(expanded_token_type_ids.data_ptr<int32_t>() + new_loc_idx,
                   token_type_ids.data_ptr<int32_t>() + old_loc_idx,
                   sizeof(int32_t) * copy_len);
        }
        *(new_locs.data_ptr<int32_t>() + i) = copy_len + new_loc_idx;

        auto* target = expanded_ids.data_ptr<int32_t>() + new_loc_idx + copy_len;
        if (feature_hashes.has_value()) {
            const auto& hashes = feature_hashes->at(i);
            if (!hashes.defined() || !hashes.device().is_cpu() || hashes.scalar_type() != torch::kInt32
                || hashes.dim() != 1 || hashes.numel() != mm_embedding[i].size(0)) {
                return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid multimodal feature hashes");
            }
            auto contiguous_hashes = hashes.contiguous();
            memcpy(target, contiguous_hashes.data_ptr<int32_t>(), contiguous_hashes.nbytes());
        } else {
            RETURN_IF_STATUS_ERROR(getFeatureHash(target, mm_embedding[i]));
        }

        new_loc_idx += copy_len + mm_embedding[i].sizes()[0];
        old_loc_idx = loc.second;
    }
    if (expanded_ids.size(0) - new_loc_idx != token_ids.size(0) - old_loc_idx) {
        return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "expanded length calculate error");
    }
    memcpy(expanded_ids.data_ptr<int32_t>() + new_loc_idx,
           token_ids.data_ptr<int32_t>() + old_loc_idx,
           sizeof(int32_t) * (expanded_ids.size(0) - new_loc_idx));
    if (token_type_ids.defined()) {
        memcpy(expanded_token_type_ids.data_ptr<int32_t>() + new_loc_idx,
               token_type_ids.data_ptr<int32_t>() + old_loc_idx,
               sizeof(int32_t) * (expanded_ids.size(0) - new_loc_idx));
    }
    return ExpandedOutput(
        std::move(expanded_ids), std::move(expanded_token_type_ids), std::move(token_masks), std::move(new_locs));
}

// The renderer emits one placeholder per media item. A video expands to
// frame-specific image spans with text timestamps between their embeddings.
ErrorResult<ExpandedOutput> MultimodalProcessor::expandNativeVisionTokenIds(
    const GenerateInput&                             input,
    const std::vector<torch::Tensor>&                features,
    const std::optional<std::vector<torch::Tensor>>& feature_hashes,
    const std::vector<torch::Tensor>&                layouts) {
    const auto& ids = input.input_ids;
    if (!ids.defined() || ids.dim() != 1 || !ids.device().is_cpu() || !ids.is_contiguous()
        || ids.scalar_type() != torch::kInt32 || !feature_hashes || feature_hashes->size() != features.size()
        || layouts.size() != features.size()) {
        return {ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid GLM Loop ViT output for token expansion"};
    }
    CHECK_AND_RETURN_REF(tags, getMultimodalTags(ids));
    if (!input.multimodal_inputs || tags.size() != input.multimodal_inputs->size()) {
        return {ErrorCode::MM_WRONG_FORMAT_ERROR, "GLM Loop media placeholders do not match inputs"};
    }

    const auto*          tokens = ids.data_ptr<int32_t>();
    std::vector<int32_t> output_ids;
    std::vector<int32_t> mask;
    std::vector<int32_t> locations;
    int64_t              cursor = 0;
    size_t               media = 0;
    const auto append_text = [&](const int32_t* begin, const int32_t* end) {
        output_ids.insert(output_ids.end(), begin, end);
        mask.insert(mask.end(), end - begin, 1);
    };
    for (size_t index = 0; index < features.size(); ++index) {
        if (!isNativeVisionLayout(layouts[index])) {
            return {ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid GLM Loop frame layout"};
        }
        const auto layout = layouts[index].contiguous();
        const auto* data = layout.data_ptr<int32_t>();
        const auto group_start = data[1], prefix_len = data[2], suffix_len = data[3];
        if ((group_start != 0 && group_start != 1) || (index == 0 && !group_start) || prefix_len < 0
            || suffix_len < 0 || int64_t(prefix_len) + suffix_len + 4 != layout.numel()) {
            return {ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid GLM Loop frame layout"};
        }
        int64_t text_length = 0;
        if (group_start) {
            if (media == tags.size()) {
                return {ErrorCode::MM_WRONG_FORMAT_ERROR, "GLM Loop layout exceeds media placeholder count"};
            }
            text_length = tags[media].first - cursor;
        }
        const auto& hashes = (*feature_hashes)[index];
        if (!features[index].defined() || features[index].dim() != 2 || !hashes.defined() || !hashes.device().is_cpu()
            || hashes.scalar_type() != torch::kInt32 || hashes.dim() != 1 || hashes.numel() <= 0
            || hashes.numel() != features[index].size(0)) {
            return {ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid GLM Loop feature hashes"};
        }
        if (int64_t(output_ids.size()) + text_length + prefix_len + suffix_len + hashes.numel() >= max_seq_len_) {
            return {ErrorCode::MM_LONG_PROMPT_ERROR, "input after GLM Loop token expansion exceeds max_seq_len"};
        }
        if (group_start) {
            append_text(tokens + cursor, tokens + tags[media].first);
            cursor = tags[media++].second;
        }
        append_text(data + 4, data + 4 + prefix_len);
        locations.push_back(output_ids.size());
        const auto  contiguous_hashes = hashes.contiguous();
        const auto* hash_values       = contiguous_hashes.data_ptr<int32_t>();
        output_ids.insert(output_ids.end(), hash_values, hash_values + hashes.numel());
        mask.insert(mask.end(), hashes.numel(), 0);
        append_text(data + 4 + prefix_len, data + layout.numel());
    }
    if (media != tags.size()) {
        return {ErrorCode::MM_WRONG_FORMAT_ERROR, "GLM Loop layout does not cover all media placeholders"};
    }
    if (int64_t(output_ids.size()) + ids.numel() - cursor >= max_seq_len_) {
        return {ErrorCode::MM_LONG_PROMPT_ERROR, "input after GLM Loop token expansion exceeds max_seq_len"};
    }
    append_text(tokens + cursor, tokens + ids.numel());
    return ExpandedOutput(torch::tensor(output_ids, torch::kInt32),
                          {},
                          torch::tensor(mask, torch::kInt32),
                          torch::tensor(locations, torch::kInt32));
}

ErrorResult<std::map<int, int>> MultimodalProcessor::getNativeVisionLengths(
    const GenerateInput&               input,
    const std::vector<torch::Tensor>&  features,
    const std::vector<torch::Tensor>&  layouts) {
    if (!input.multimodal_inputs || features.size() != layouts.size()) {
        return {ErrorCode::MM_WRONG_FORMAT_ERROR, "GLM Loop vision layouts do not match the media inputs"};
    }
    std::map<int, int> lengths;
    size_t media_count = 0;
    for (size_t i = 0; i < layouts.size(); ++i) {
        const auto& layout = layouts[i];
        if (!isNativeVisionLayout(layout)) {
            return {ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid GLM Loop media layout"};
        }
        const auto group_start = layout.data_ptr<int32_t>()[layout.stride(0)];
        if (group_start != 0 && group_start != 1) {
            return {ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid GLM Loop media group marker"};
        }
        media_count += group_start;
        if (media_count == 0 || media_count > input.multimodal_inputs->size()) {
            return {ErrorCode::MM_WRONG_FORMAT_ERROR, "GLM Loop media groups do not match the media inputs"};
        }
        lengths[(*input.multimodal_inputs)[media_count - 1].mm_type] += features[i].size(0);
    }
    if (media_count != input.multimodal_inputs->size()) {
        return {ErrorCode::MM_WRONG_FORMAT_ERROR, "GLM Loop media groups do not match the media inputs"};
    }
    return std::move(lengths);
}

ErrorResult<std::vector<std::pair<int32_t, int32_t>>>
MultimodalProcessor::getMultimodalTags(const torch::Tensor& token_ids) {
    try {
        const auto* data = token_ids.data_ptr<int32_t>();
        return getMultimodalTokenSpans({data, data + token_ids.numel()}, sep_token_ids_, include_sep_tokens_);
    } catch (const std::exception& error) {
        return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, error.what());
    }
}

ErrorInfo MultimodalProcessor::checkExpandLength(const ExpandedOutput& expand_output) {
    if (expand_output.expanded_ids.numel() >= max_seq_len_) {
        std::stringstream exception_str;
        exception_str << "input after multimodal process is " << expand_output.expanded_ids.numel() << " > max_seq_len("
                      << max_seq_len_ << ")";
        return ErrorInfo(ErrorCode::MM_LONG_PROMPT_ERROR, exception_str.str());
    }
    return ErrorInfo::OkStatus();
}

ErrorResult<MultimodalOutput> MultimodalProcessor::V41MultimodalEmbedding(
    const V41RequestInputs& inputs, const std::string&, int64_t timeout_ms, int64_t, grpc::ServerContext*) {
    py::gil_scoped_acquire acquire;
    if (mm_process_engine_.is_none()) {
        return ErrorInfo(ErrorCode::MM_EMPTY_ENGINE_ERROR, "V4.1 prepared images require a local ViT engine");
    }
    try {
        py::list images;
        for (const auto& image : inputs.images) {
            py::dict record;
            record["start"]              = image.start;
            record["n_vit_h"]            = image.n_vit_h;
            record["n_vit_w"]            = image.n_vit_w;
            record["patches"]            = image.patches;
            record["types"]              = image.types;
            record["content_sha256"]     = image.content_sha256;
            record["processor_identity"] = image.processor_identity;
            images.append(std::move(record));
        }
        auto             result = mm_process_engine_.attr("submit_v41")(images, timeout_ms);
        MultimodalOutput output;
        for (auto item : result.attr("embeddings")) {
            output.mm_features.push_back(py::cast<torch::Tensor>(item));
        }
        return output;
    } catch (const py::error_already_set& error) {
        return ErrorInfo(ErrorCode::MM_PROCESS_ERROR, error.what());
    }
}

ErrorResult<ExpandedOutput>
MultimodalProcessor::useExpandedTokenLayout(const GenerateInput&                             input,
                                            const std::vector<torch::Tensor>&                features,
                                            const std::optional<std::vector<torch::Tensor>>& feature_hashes,
                                            const std::optional<std::vector<torch::Tensor>>& positions) {
    const auto& layout = input.multimodal_token_layout.value();
    const auto& ids    = input.input_ids;
    if (layout.spans.empty() || layout.spans.size() != features.size()
        || (feature_hashes.has_value() && feature_hashes->size() != features.size())) {
        return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid frontend multimodal token layout");
    }
    if (!ids.defined() || !ids.device().is_cpu() || ids.scalar_type() != torch::kInt32 || ids.dim() != 1
        || !ids.is_contiguous()) {
        return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid expanded multimodal token ids");
    }
    RETURN_IF_STATUS_ERROR(checkExpandLength(ExpandedOutput(ids)));
    const bool has_grids = std::any_of(layout.position_grids.begin(), layout.position_grids.end(),
                                       [](const auto& grid) { return grid.has_value(); });
    if (has_grids && (layout.position_grids.size() != features.size() || !positions
                      || positions->size() != features.size())) {
        return {ErrorCode::MM_WRONG_FORMAT_ERROR, "frontend multimodal grids do not match ViT output"};
    }
    int64_t                    previous_end   = 0;
    bool                       hashes_changed = false;
    std::vector<torch::Tensor> verified_hashes;
    verified_hashes.reserve(features.size());
    for (size_t i = 0; i < layout.spans.size(); ++i) {
        const auto [offset, length] = layout.spans[i];
        const int64_t end           = int64_t(offset) + length;
        if (offset < previous_end || length <= 0 || end > ids.numel() || !features[i].defined() || features[i].dim() < 1
            || features[i].size(0) != length) {
            return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "frontend multimodal spans do not match ViT output");
        }
        if (has_grids && (!layout.position_grids[i]
                          || !matchesPositionGrid((*positions)[i], *layout.position_grids[i], length))) {
            return {ErrorCode::MM_PROCESS_ERROR, "ViT positions differ from the frontend multimodal position grid"};
        }
        previous_end = end;
        // Metadata can outlive an embedding. Check the fetched result before
        // using frontend hashes as KV-cache keys; never publish mismatched data.
        torch::Tensor hashes;
        try {
            hashes = feature_hashes.has_value() ? feature_hashes->at(i) : getMultimodalFeatureHash(features[i]);
        } catch (const std::exception& error) {
            return ErrorInfo(ErrorCode::MM_PROCESS_ERROR, error.what());
        }
        if (!hashes.defined() || !hashes.device().is_cpu() || hashes.scalar_type() != torch::kInt32 || hashes.dim() != 1
            || hashes.numel() != length) {
            return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "invalid ViT feature hashes for expanded input");
        }
        hashes = hashes.contiguous();
        if (memcmp(ids.data_ptr<int32_t>() + offset, hashes.data_ptr<int32_t>(), hashes.nbytes()) != 0) {
            hashes_changed = true;
        }
        verified_hashes.push_back(std::move(hashes));
    }
    if (hashes_changed && input.generate_config && input.generate_config->pd_separation) {
        return ErrorInfo(ErrorCode::MM_PROCESS_ERROR, "Prefill ViT feature hashes differ from the PD handoff tokens");
    }
    // Recomputed embeddings can differ after cache eviction. Preserve all text
    // and offsets, but make actual KV-cache keys describe the fetched values.
    // Validate every segment before making changes. Matching hashes reuse the
    // input storage; changed hashes copy it without rescanning or splicing.
    auto expanded_ids = hashes_changed ? ids.clone() : ids;
    auto mask         = torch::ones({ids.numel()}, torch::kInt32);
    auto locs         = torch::empty({int64_t(layout.spans.size())}, torch::kInt32);
    for (size_t i = 0; i < layout.spans.size(); ++i) {
        const auto [offset, length] = layout.spans[i];
        locs.data_ptr<int32_t>()[i] = offset;
        std::fill(mask.data_ptr<int32_t>() + offset, mask.data_ptr<int32_t>() + offset + length, 0);
        if (hashes_changed) {
            memcpy(expanded_ids.data_ptr<int32_t>() + offset,
                   verified_hashes[i].data_ptr<int32_t>(),
                   verified_hashes[i].nbytes());
        }
    }
    return ExpandedOutput(std::move(expanded_ids), {}, std::move(mask), std::move(locs));
}

ErrorInfo MultimodalProcessor::updateMultimodalFeatures(std::shared_ptr<rtp_llm::GenerateInput>& input,
                                                        grpc::ServerContext*                     server_context) {
    if (input->generate_config && input->generate_config->calculate_loss) {
        return ErrorInfo(ErrorCode::MM_NOT_SUPPORTED_ERROR, "cannot calculate loss in multimodal query");
    }
    std::string ip_port = "";
    if (input->generate_config) {
        for (auto& role_addr : input->generate_config->role_addrs) {
            if (role_addr.role == RoleType::VIT) {
                ip_port = role_addr.ip + ":" + std::to_string(role_addr.grpc_port);
                break;
            }
        }
    }
    if (input->v41_inputs) {
        const auto& prepared   = *input->v41_inputs;
        const auto  cpu_vector = [](const torch::Tensor& tensor, torch::ScalarType dtype) {
            return tensor.defined() && tensor.device().is_cpu() && tensor.dim() == 1 && tensor.scalar_type() == dtype;
        };
        if (!cpu_vector(input->input_ids, torch::kInt32) || !cpu_vector(prepared.token_types, torch::kInt32)
            || !cpu_vector(prepared.image_mask, torch::kBool)
            || prepared.token_types.numel() != input->input_ids.numel()
            || prepared.image_mask.numel() != input->input_ids.numel()) {
            return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "V4.1 token metadata must match the input token vector");
        }
        const int64_t token_count = input->input_ids.numel();
        if (token_count >= max_seq_len_) {
            return ErrorInfo(ErrorCode::MM_LONG_PROMPT_ERROR, "V4.1 prepared input exceeds the model sequence length");
        }
        auto        token_types = prepared.token_types.contiguous();
        auto        image_mask  = prepared.image_mask.contiguous();
        const auto* kinds       = token_types.data_ptr<int32_t>();
        const auto* mask        = image_mask.data_ptr<bool>();
        for (int64_t i = 0; i < token_count; ++i) {
            if (kinds[i] < -1 || kinds[i] > 3 || mask[i] != (kinds[i] != -1)) {
                return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "Invalid V4.1 token type or image mask");
            }
        }
        int64_t previous_end = 0;
        for (const auto& image : prepared.images) {
            if (!cpu_vector(image.types, torch::kInt32) || image.types.numel() == 0 || image.start < previous_end
                || image.types.numel() > token_count || image.start > token_count - image.types.numel()) {
                return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "Invalid V4.1 image span");
            }
            for (int64_t i = previous_end; i < image.start; ++i) {
                if (kinds[i] != -1) {
                    return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "V4.1 image spans do not cover token metadata");
                }
            }
            auto        image_types = image.types.contiguous();
            const auto* image_kinds = image_types.data_ptr<int32_t>();
            for (int64_t i = 0; i < image_types.numel(); ++i) {
                if (image_kinds[i] < 0 || image_kinds[i] != kinds[image.start + i]) {
                    return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "V4.1 image types do not match token metadata");
                }
            }
            previous_end = image.start + image_types.numel();
        }
        for (int64_t i = previous_end; i < token_count; ++i) {
            if (kinds[i] != -1) {
                return ErrorInfo(ErrorCode::MM_WRONG_FORMAT_ERROR, "V4.1 image spans do not cover token metadata");
            }
        }
        std::vector<torch::Tensor> features;
        if (!prepared.images.empty()) {
            int64_t timeout_ms = 0;
            if (input->generate_config && input->generate_config->timeout_ms > 0) {
                const auto elapsed_ms = input->begin_time_us > 0 ? (currentTimeUs() - input->begin_time_us) / 1000 : 0;
                timeout_ms            = input->generate_config->timeout_ms - elapsed_ms;
                if (timeout_ms <= 0) {
                    return ErrorInfo(ErrorCode::GENERATE_TIMEOUT, "V4.1 ViT request deadline exceeded");
                }
            }
            CHECK_AND_RETURN_REF(
                result, V41MultimodalEmbedding(prepared, ip_port, timeout_ms, input->request_id, server_context));
            features = std::move(result.mm_features);
        }
        if (features.size() != prepared.images.size()) {
            return ErrorInfo(ErrorCode::MM_PROCESS_ERROR, "V4.1 ViT returned an unexpected image count");
        }
        auto locs = torch::empty({static_cast<int64_t>(features.size())}, torch::kInt32);
        for (size_t index = 0; index < features.size(); ++index) {
            if (features[index].dim() != 2 || features[index].size(0) != prepared.images[index].types.numel()) {
                return ErrorInfo(ErrorCode::MM_PROCESS_ERROR, "V4.1 ViT returned an invalid image span");
            }
            locs.data_ptr<int32_t>()[index] = prepared.images[index].start;
        }
        input->multimodal_features = std::move(features);
        input->text_tokens_mask    = prepared.image_mask.logical_not().to(torch::kInt32);
        input->mm_locs             = std::move(locs);
        input->mm_position_ids.reset();
        return ErrorInfo::OkStatus();
    }
    CHECK_AND_RETURN_REF(
        mm_embedding_res,
        MultimodalEmbedding(input->multimodal_inputs.value(), ip_port, input->request_id, server_context));
    auto                       mm_features = std::move(mm_embedding_res.mm_features);
    std::vector<torch::Tensor> mm_extra_input;
    if (mm_embedding_res.mm_extra_input.has_value()) {
        mm_extra_input = std::move(mm_embedding_res.mm_extra_input.value());
    }
    // RDMA retains extra tensors on CUDA, unlike inline RPC. Native vision
    // layouts are prompt metadata consumed on the CPU, not DeepStack features.
    // Probe only integer layout candidates; leave all other model extras intact.
    for (auto& extra : mm_extra_input) {
        if (extra.defined() && extra.is_cuda() && extra.scalar_type() == torch::kInt32
            && extra.dim() == 1 && extra.numel() >= 4
            && extra[0].item<int32_t>() == kGlmLoopVisionLayout) {
            extra = extra.to(torch::kCPU);
        }
    }
    const bool native_vision =
        std::any_of(mm_extra_input.begin(), mm_extra_input.end(), isNativeVisionLayout);
    if (native_vision && (!mm_embedding_res.mm_position_ids
                          || mm_embedding_res.mm_position_ids->size() != mm_features.size())) {
        return {ErrorCode::MM_WRONG_FORMAT_ERROR, "GLM Loop ViT positions do not match the embeddings"};
    }
    const auto expand = [&]() -> ErrorResult<ExpandedOutput> {
        if (input->multimodal_token_layout) {
            return useExpandedTokenLayout(*input,
                                          mm_features,
                                          mm_embedding_res.mm_feature_hashes,
                                          mm_embedding_res.mm_position_ids);
        }
        if (native_vision) {
            return expandNativeVisionTokenIds(*input, mm_features, mm_embedding_res.mm_feature_hashes, mm_extra_input);
        }
        return expandTokenIds(
            mm_features, input->input_ids, input->multimodal_inputs.value(), {}, mm_embedding_res.mm_feature_hashes);
    };
    CHECK_AND_RETURN_REF(expanded_ids, expand());
    RETURN_IF_STATUS_ERROR(checkExpandLength(expanded_ids));
    std::optional<std::map<int, int>> native_lengths;
    if (native_vision) {
        // Keep per-media usage even when one input video produces many frames.
        CHECK_AND_RETURN_REF(lengths, getNativeVisionLengths(*input, mm_features, mm_extra_input));
        native_lengths = std::move(lengths);
        // Native layout tensors only describe prompt text; the vision features
        // and positions are the complete model-side input.
        mm_extra_input.clear();
    }
    RETURN_IF_STATUS_ERROR(pinMultimodalTensors(mm_features, "embedding"));
    RETURN_IF_STATUS_ERROR(pinMultimodalTensors(mm_extra_input, "extra input"));
    if (native_lengths) {
        input->handoff_multimodal_lengths = std::move(native_lengths);
    }
    input->multimodal_features = std::move(mm_features);
    input->mm_position_ids     = std::move(mm_embedding_res.mm_position_ids);
    input->mm_extra_input      = std::move(mm_extra_input);
    input->input_ids           = expanded_ids.expanded_ids;
    input->text_tokens_mask    = expanded_ids.text_tokens_mask;
    input->mm_locs             = expanded_ids.locs;
    return ErrorInfo::OkStatus();
}

ErrorInfo MultimodalProcessor::updateMultimodalFeatures(std::shared_ptr<rtp_llm::EmbeddingInput>&    input,
                                                        const std::vector<rtp_llm::MultimodalInput>& mm_inputs,
                                                        const std::string&                           vit_role_addr,
                                                        grpc::ServerContext*                         server_context) {
    CHECK_AND_RETURN_REF(mm_embedding_res,
                         MultimodalEmbedding(mm_inputs, vit_role_addr, input->request_id, server_context));
    MultimodalFeature mm_features;
    mm_features.features = std::move(mm_embedding_res.mm_features);
    CHECK_AND_RETURN_REF(expanded_ids,
                         expandTokenIds(mm_features.features,
                                        input->token_ids,
                                        mm_inputs,
                                        input->token_type_ids,
                                        mm_embedding_res.mm_feature_hashes));
    mm_features.expanded_ids     = expanded_ids.expanded_ids;
    mm_features.text_tokens_mask = expanded_ids.text_tokens_mask;
    mm_features.locs             = expanded_ids.locs;
    input->multimodal_features.emplace(mm_features);
    input->token_ids      = expanded_ids.expanded_ids;
    input->token_type_ids = expanded_ids.token_type_ids;
    if (input->input_lengths.numel() == 1 && expanded_ids.expanded_ids.defined()) {
        input->input_lengths.data_ptr<int32_t>()[0] = expanded_ids.expanded_ids.size(0);
        input->total_length                         = expanded_ids.expanded_ids.size(0);
    }
    return ErrorInfo::OkStatus();
}

ErrorResult<MultimodalFeature>
MultimodalProcessor::getMultimodalFeatures(const torch::Tensor&                         input_ids,
                                           const std::vector<rtp_llm::MultimodalInput>& mm_inputs) {
    MultimodalFeature mm_features;
    CHECK_AND_RETURN_REF(mm_embedding_res, MultimodalEmbedding(mm_inputs));
    mm_features.features = std::move(mm_embedding_res.mm_features);
    CHECK_AND_RETURN_REF(
        expanded_ids,
        expandTokenIds(mm_features.features, input_ids, mm_inputs, {}, mm_embedding_res.mm_feature_hashes));
    mm_features.expanded_ids     = expanded_ids.expanded_ids;
    mm_features.text_tokens_mask = expanded_ids.text_tokens_mask;
    mm_features.locs             = expanded_ids.locs;
    return mm_features;
}

}  // namespace rtp_llm
