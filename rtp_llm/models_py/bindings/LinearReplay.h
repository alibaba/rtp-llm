#pragma once

#include <array>
#include <string>
#include <vector>
#include <torch/extension.h>

namespace rtp_llm {

// Group rows follow the accompanying block table until projected for a model.
struct LinearReplayInputs {
    std::vector<std::string> pool_tags;
    torch::Tensor slot_ids;
    torch::Tensor active_block_ids;
    torch::Tensor prev_accept_lengths;
    torch::Tensor history_valid_lengths;
    torch::Tensor history_log_banks;
    torch::Tensor init_kinds;
    torch::Tensor state_read_block_ids;
    torch::Tensor anchor_processed_lengths;

    std::array<torch::Tensor*, 8> tensors() {
        return {&slot_ids,
                &active_block_ids,
                &prev_accept_lengths,
                &history_valid_lengths,
                &history_log_banks,
                &init_kinds,
                &state_read_block_ids,
                &anchor_processed_lengths};
    }

    std::array<const torch::Tensor*, 8> tensors() const {
        return {&slot_ids,
                &active_block_ids,
                &prev_accept_lengths,
                &history_valid_lengths,
                &history_log_banks,
                &init_kinds,
                &state_read_block_ids,
                &anchor_processed_lengths};
    }

    LinearReplayInputs slice(int64_t start, int64_t count) const {
        auto result = *this;
        for (auto* tensor : result.tensors()) {
            *tensor = tensor->narrow(tensor->dim() == 2 ? 1 : 0, start, count);
        }
        return result;
    }

    static LinearReplayInputs
    allocate(int64_t batch, int64_t groups, torch::Device device = torch::kCUDA, bool pin_memory = false) {
        TORCH_CHECK(!pin_memory || device.is_cpu(), "pinned LINEAR replay metadata must use a CPU device");
        LinearReplayInputs result;
        auto               i32 = torch::TensorOptions().dtype(torch::kInt32).device(device);
        if (pin_memory) {
            i32 = i32.pinned_memory(true);
        }
        result.slot_ids                 = torch::empty({batch}, i32);
        result.active_block_ids         = torch::empty({groups, batch}, i32);
        result.prev_accept_lengths      = torch::empty({batch}, i32);
        result.history_valid_lengths    = torch::empty({batch}, i32);
        result.history_log_banks        = torch::empty({batch}, i32);
        result.init_kinds               = torch::empty({batch}, i32);
        result.state_read_block_ids     = torch::empty({groups, batch}, i32);
        result.anchor_processed_lengths = torch::empty({batch}, i32);
        return result;
    }

    static LinearReplayInputs
    allocateInactive(int64_t batch, int64_t groups, torch::Device device = torch::kCUDA, bool pin_memory = false) {
        auto result = allocate(batch, groups, device, pin_memory);
        for (auto* tensor : result.tensors()) {
            tensor->zero_();
        }
        result.slot_ids.fill_(-1);
        result.active_block_ids.fill_(-1);
        result.state_read_block_ids.fill_(-1);
        return result;
    }
};

}  // namespace rtp_llm

namespace torch_ext {

struct LinearReplayLayerCache {
    torch::Tensor k;
    torch::Tensor u;
    torch::Tensor g;
    torch::Tensor conv_inputs;
};

}  // namespace torch_ext
