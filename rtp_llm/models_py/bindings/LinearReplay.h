#pragma once

#include <array>
#include <torch/extension.h>

namespace rtp_llm {

// Request rows stay on device; group-indexed fields use physical cache group IDs.
struct LinearReplayInputs {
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

    static constexpr int64_t packedPrefixCount(int64_t batch, int64_t groups) {
        return (1 + 2 * groups) * batch;
    }

    static constexpr int64_t packedElementCount(int64_t batch, int64_t groups) {
        return (6 + 2 * groups) * batch;
    }

    static LinearReplayInputs bindPacked(const torch::Tensor& packed, int64_t batch, int64_t groups) {
        TORCH_CHECK(batch >= 0 && groups >= 0, "LINEAR replay dimensions must be non-negative");
        const int64_t ge = groups * batch, total = packedElementCount(batch, groups);
        TORCH_CHECK(packed.defined() && packed.dim() == 1 && packed.numel() == total && packed.is_contiguous()
                        && packed.scalar_type() == torch::kInt32,
                    "LINEAR replay packed buffer mismatch");
        LinearReplayInputs r;
        int64_t            off = 0;
        auto               pop = [&](int64_t n) {
            auto t = packed.narrow(0, off, n);
            off += n;
            return t;
        };
        r.slot_ids                 = pop(batch);
        r.active_block_ids         = pop(ge).view({groups, batch});
        r.state_read_block_ids     = pop(ge).view({groups, batch});
        r.prev_accept_lengths      = pop(batch);
        r.history_valid_lengths    = pop(batch);
        r.history_log_banks        = pop(batch);
        r.init_kinds               = pop(batch);
        r.anchor_processed_lengths = pop(batch);
        return r;
    }

    static torch::Tensor allocPacked(int64_t batch, int64_t groups, torch::Device device, bool pin_memory) {
        TORCH_CHECK(!pin_memory || device.is_cpu(), "pinned LINEAR replay metadata must use CPU");
        TORCH_CHECK(batch >= 0 && groups >= 0, "LINEAR replay dimensions must be non-negative");
        return torch::empty({packedElementCount(batch, groups)},
                            torch::TensorOptions().dtype(torch::kInt32).device(device).pinned_memory(pin_memory));
    }

    static LinearReplayInputs
    allocate(int64_t batch, int64_t groups, torch::Device device = torch::kCUDA, bool pin_memory = false) {
        return bindPacked(allocPacked(batch, groups, device, pin_memory), batch, groups);
    }

    static LinearReplayInputs
    allocateInactive(int64_t batch, int64_t groups, torch::Device device = torch::kCUDA, bool pin_memory = false) {
        auto          packed = allocPacked(batch, groups, device, pin_memory);
        const int64_t p = packedPrefixCount(batch, groups), s = packed.numel() - p;
        if (p > 0) {
            packed.narrow(0, 0, p).fill_(-1);
        }
        if (s > 0) {
            packed.narrow(0, p, s).zero_();
        }
        return bindPacked(packed, batch, groups);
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
