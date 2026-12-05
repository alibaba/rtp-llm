#pragma once

#include <cstdint>
#include <optional>

#include <torch/extension.h>

#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/models_py/bindings/core/TensorHolder.h"

namespace rtp_llm {

struct SequenceParallelPadGeometry {
    bool    prefill        = false;
    int64_t extra_requests = 0;
    int64_t extra_tokens   = 0;
    int64_t dummy_width    = 0;
    int64_t padded_tokens  = 0;
};

class SequenceParallelPadder final {
public:
    SequenceParallelPadder() = default;
    SequenceParallelPadder(bool enabled, int64_t tp_size, bool enable_prefill_cp, bool packed_mtp_draft_update):
        enabled_(enabled),
        tp_size_(tp_size),
        enable_prefill_cp_(enable_prefill_cp),
        packed_mtp_draft_update_(packed_mtp_draft_update) {}

    bool enabled() const {
        return enabled_;
    }

    bool usesPadding(const GptModelInputs& inputs) const;

    SequenceParallelPadGeometry computeGeometry(const GptModelInputs& source) const;

    GptModelInputs padInputs(const GptModelInputs& source, TensorHolder& buffer_holder) const;

    torch::Tensor slicePublicationBlockTable(const torch::Tensor&  table,
                                             const GptModelInputs& inputs,
                                             const GptModelInputs* logical_inputs) const;

    std::optional<int64_t> localWarmUpTokenCount(const GptModelInputs& inputs) const;

private:
    bool    enabled_                 = false;
    int64_t tp_size_                 = 1;
    bool    enable_prefill_cp_       = false;
    bool    packed_mtp_draft_update_ = false;
};

}  // namespace rtp_llm
