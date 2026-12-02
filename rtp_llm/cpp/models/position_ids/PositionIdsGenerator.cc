#include "rtp_llm/cpp/models/position_ids/PositionIdsGenerator.h"

using namespace std;

namespace rtp_llm {

torch::Tensor PositionIdsGenerator::generatePositionIds(int32_t                         input_len,
                                                        PositionIdsStyle                style,
                                                        optional<torch::Tensor>         mm_locs,
                                                        optional<vector<torch::Tensor>> mm_position_ids) {
    torch::Tensor res;
    int32_t*      position_ids;
    switch (style) {
        case PositionIdsStyle::DEFAULT: {
            res          = torch::empty({(int64_t)input_len}, torch::kInt32);
            position_ids = res.data_ptr<int32_t>();
            for (int32_t i = 0; i < input_len; ++i) {
                position_ids[i] = i;
            }
            break;
        }
        case PositionIdsStyle::MMWITHTAG: {
            res             = torch::empty({(int64_t)input_len}, torch::kInt32);
            position_ids    = res.data_ptr<int32_t>();
            int32_t now_pos = 0, now_id = 0, mm_idx = 0;
            if (!mm_locs && !mm_position_ids) {
                for (int32_t i = 0; i < input_len; ++i) {
                    position_ids[i] = i;
                }
            } else {
                int32_t* mm_loc_data = mm_locs.value().data_ptr<int32_t>();
                auto     mm_pos_ids  = mm_position_ids.value();
                while (now_pos < input_len) {
                    if (mm_idx >= mm_locs.value().numel() || now_pos < mm_loc_data[mm_idx]) {
                        position_ids[now_pos++] = now_id++;
                    } else {
                        auto* mm_pos_data = mm_pos_ids[mm_idx].data_ptr<int32_t>();
                        for (int32_t i = 0; i < mm_pos_ids[mm_idx].numel(); ++i) {
                            position_ids[now_pos + i] = mm_pos_data[i] + now_id;
                        }
                        now_pos += mm_pos_ids[mm_idx].numel();
                        now_id = position_ids[now_pos - 1] + 1;
                        mm_idx++;
                    }
                }
            }
            break;
        }
        case PositionIdsStyle::MROPE: {
            res             = torch::empty({(int64_t)input_len, 3}, torch::kInt32);
            position_ids    = res.data_ptr<int32_t>();
            int32_t now_pos = 0, now_id = 0, mm_idx = 0;

            if ((!mm_locs || mm_locs->numel() == 0) && (!mm_position_ids || mm_position_ids->empty())) {
                for (int32_t i = 0; i < input_len; ++i) {
                    position_ids[3 * i] = position_ids[3 * i + 1] = position_ids[3 * i + 2] = i;
                }
            } else {
                TORCH_CHECK(mm_locs && mm_position_ids && mm_locs->numel() == static_cast<int64_t>(mm_position_ids->size()),
                            "M-RoPE requires positions for every media span");
                const auto* mm_loc_data = mm_locs->data_ptr<int32_t>();
                const auto& mm_pos_ids  = *mm_position_ids;
                while (now_pos < input_len) {
                    if (mm_idx >= mm_locs.value().numel() || now_pos < mm_loc_data[mm_idx]) {
                        position_ids[now_pos * 3] = position_ids[now_pos * 3 + 1] = position_ids[now_pos * 3 + 2] =
                            now_id;
                        now_pos++;
                        now_id++;
                    } else {
                        const auto media_positions = mm_pos_ids[mm_idx].contiguous();
                        TORCH_CHECK(media_positions.dim() == 2 && media_positions.size(1) == 3
                                        && media_positions.device().is_cpu(),
                                    "M-RoPE media positions must be contiguous CPU [rows, 3] tensors");
                        const auto feature_len = media_positions.size(0);
                        TORCH_CHECK(feature_len > 0 && feature_len <= input_len - now_pos
                                        && now_pos == mm_loc_data[mm_idx],
                                    "M-RoPE media span exceeds the input token range");
                        const auto* mm_pos_id = media_positions.data_ptr<int32_t>();
                        for (int32_t i = 0; i < feature_len; ++i) {
                            const int32_t now_pos_tmp = now_pos + i;
                            position_ids[3 * now_pos_tmp]     = mm_pos_id[3 * i] + now_id;
                            position_ids[3 * now_pos_tmp + 1] = mm_pos_id[3 * i + 1] + now_id;
                            position_ids[3 * now_pos_tmp + 2] = mm_pos_id[3 * i + 2] + now_id;
                        }
                        now_pos = now_pos + feature_len;
                        now_id  = std::max(position_ids[3 * now_pos - 1],
                                          std::max(position_ids[3 * now_pos - 2], position_ids[3 * now_pos - 3]))
                                 + 1;
                        mm_idx++;
                    }
                }
                TORCH_CHECK(mm_idx == mm_locs->numel(), "M-RoPE media span starts outside the input token range");
            }
            break;
        }
    }
    return res;
}

void PositionIdsGenerator::generateNextPositionId(int32_t*         now_pos,
                                                  int32_t          now_len,
                                                  PositionIdsStyle style,
                                                  torch::Tensor    context_pos_ids) {
    int32_t context_len = 0;
    switch (style) {
        case PositionIdsStyle::DEFAULT:
            now_pos[0] = now_len - 1;
            break;
        case PositionIdsStyle::MMWITHTAG:
            context_len = context_pos_ids.numel();
            now_pos[0]  = context_pos_ids.data_ptr<int32_t>()[context_len - 1] + now_len - context_len;
            break;
        case PositionIdsStyle::MROPE: {
            context_len              = context_pos_ids.numel();
            int32_t* context_pos     = context_pos_ids.data_ptr<int32_t>();
            int32_t  last_pos_max_id = std::max(context_pos[context_len - 1],
                                               std::max(context_pos[context_len - 2], context_pos[context_len - 3]));
            now_pos[0] = now_pos[1] = now_pos[2] = last_pos_max_id + now_len - context_len / 3;
            break;
        }
    }
}

}  // namespace rtp_llm
