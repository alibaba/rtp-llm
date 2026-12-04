#pragma once

#include "model_rpc_service.pb.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

// The inline RTP worker concatenates embedding, position and hash tensors on
// dimension zero, and appends extra inputs in image order.
namespace image_shards {
inline bool eligible(const MultimodalInputsPB& request) {
    constexpr int image_type = 1;  // MMUrlType.IMAGE
    const auto& images = request.multimodal_inputs();
    return images.size() >= 2 && !request.support_rdma() && !request.has_v41_inputs() &&
           request.GetReflection()->GetUnknownFields(request).empty() &&
           std::all_of(images.begin(), images.end(), [](const auto& item) {
               const auto& t = item.multimodal_tensor();
               const bool url_only = !item.has_multimodal_tensor() || t.ByteSizeLong() == 0 ||
                   (t.shape_size() == 1 && (t.shape(0) == 0 ||
                    (t.shape(0) == 1 && t.data_type() == TensorPB::FP32 && t.fp32_data().size() == 4)));
               return item.multimodal_type() == image_type && !item.multimodal_url().empty() && url_only;
           });
}

inline std::string* payload(TensorPB& tensor) {
    switch (tensor.data_type()) {
        case TensorPB::FP32: return tensor.mutable_fp32_data();
        case TensorPB::INT32: return tensor.mutable_int32_data();
        case TensorPB::FP16: return tensor.mutable_fp16_data();
        case TensorPB::BF16: return tensor.mutable_bf16_data();
        default: return nullptr;
    }
}

inline bool append_tensor(TensorPB& left, TensorPB& right) {
    if (left.data_type() != right.data_type() || left.shape_size() == 0 ||
        left.shape_size() != right.shape_size() || left.shape(0) < 0 || right.shape(0) < 0 ||
        left.shape(0) > std::numeric_limits<int64_t>::max() - right.shape(0) ||
        !std::equal(left.shape().begin() + 1, left.shape().end(), right.shape().begin() + 1))
        return false;
    auto* a = payload(left);
    auto* b = payload(right);
    if (!a || !b) return false;
    left.set_shape(0, left.shape(0) + right.shape(0));
    a->append(*b);
    return true;
}

inline bool valid_output(const MultimodalOutputPB& shard, int image_count) {
    if (shard.split_size_size() != image_count || shard.output_rdma_slots_size() ||
        !shard.has_multimodal_embedding() || !shard.multimodal_embedding().shape_size() ||
        !shard.GetReflection()->GetUnknownFields(shard).empty()) return false;
    int64_t rows = 0;
    for (int size : shard.split_size()) {
        if (size < 0) return false;
        rows += size;
    }
    return shard.multimodal_embedding().shape(0) == rows;
}

inline bool merge(MultimodalOutputPB& left, MultimodalOutputPB& right, int left_count, int right_count) {
    if (!valid_output(left, left_count) || !valid_output(right, right_count) ||
        left.has_multimodal_pos_id() != right.has_multimodal_pos_id() ||
        left.has_multimodal_feature_hash() != right.has_multimodal_feature_hash() ||
        !append_tensor(*left.mutable_multimodal_embedding(), *right.mutable_multimodal_embedding()))
        return false;
    if (left.has_multimodal_pos_id() &&
        !append_tensor(*left.mutable_multimodal_pos_id(), *right.mutable_multimodal_pos_id())) return false;
    if (left.has_multimodal_feature_hash() &&
        !append_tensor(*left.mutable_multimodal_feature_hash(), *right.mutable_multimodal_feature_hash())) return false;
    left.mutable_split_size()->MergeFrom(right.split_size());
    for (auto& extra : *right.mutable_multimodal_extra_input())
        left.add_multimodal_extra_input()->Swap(&extra);
    return true;
}
}  // namespace image_shards
