#include "rtp_llm/models_py/bindings/core/ExecOpsPackedMask.h"

#include <ATen/Dispatch.h>
#include <cstdint>
#include <limits>

#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {

torch::Tensor contiguousCpuTensor(const torch::Tensor& tensor) {
    if (tensor.device().is_cpu() && tensor.is_contiguous()) {
        return tensor;
    }
    return tensor.cpu().contiguous();
}

void validatePackedMaskLogitsInputs(const torch::Tensor& logits,
                                    const torch::Tensor& packed_allow_mask,
                                    const torch::Tensor& row_indices,
                                    size_t               vocab_size) {
    RTP_LLM_CHECK_WITH_INFO(logits.defined() && (logits.dim() == 1 || logits.dim() == 2),
                            "packed mask logits must be a defined 1D or 2D tensor");
    const int64_t logits_columns = logits.dim() == 1 ? logits.size(0) : logits.size(1);
    const int64_t logits_rows    = logits.dim() == 1 ? 1 : logits.size(0);
    const int64_t logits_stride  = logits.dim() == 1 ? logits_columns : logits.stride(0);
    RTP_LLM_CHECK_WITH_INFO(logits.stride(logits.dim() - 1) == 1 && logits_stride >= logits_columns,
                            "packed mask logits rows must be non-overlapping and contiguous in the vocab dimension");
    RTP_LLM_CHECK_WITH_INFO(packed_allow_mask.defined() && packed_allow_mask.dim() == 2
                                && packed_allow_mask.scalar_type() == torch::kInt32 && packed_allow_mask.stride(1) == 1
                                && packed_allow_mask.stride(0) >= packed_allow_mask.size(1),
                            "packed allow mask rows must be non-overlapping 2D int32 data contiguous in the "
                            "bitmask dimension");
    if (row_indices.defined()) {
        RTP_LLM_CHECK_WITH_INFO(row_indices.dim() == 1 && row_indices.scalar_type() == torch::kInt32
                                    && row_indices.is_contiguous(),
                                "packed mask row indices must be a contiguous 1D int32 tensor");
        RTP_LLM_CHECK_WITH_INFO(packed_allow_mask.size(0) == row_indices.numel(),
                                "packed mask rows (%lld) must equal row index count (%lld)",
                                static_cast<long long>(packed_allow_mask.size(0)),
                                static_cast<long long>(row_indices.numel()));
    } else {
        RTP_LLM_CHECK_WITH_INFO(packed_allow_mask.size(0) <= logits_rows,
                                "identity-mapped packed mask rows (%lld) exceed logits rows (%lld)",
                                static_cast<long long>(packed_allow_mask.size(0)),
                                static_cast<long long>(logits_rows));
    }
    RTP_LLM_CHECK_WITH_INFO(vocab_size > 0 && vocab_size <= static_cast<size_t>(logits_columns),
                            "packed mask vocab_size=%zu must be in (0, logits columns=%lld]",
                            vocab_size,
                            static_cast<long long>(logits_columns));
    RTP_LLM_CHECK_WITH_INFO(logits_rows <= std::numeric_limits<int>::max()
                                && logits_stride <= std::numeric_limits<int>::max()
                                && packed_allow_mask.size(0) <= std::numeric_limits<int>::max()
                                && packed_allow_mask.size(1) <= std::numeric_limits<int>::max()
                                && packed_allow_mask.stride(0) <= std::numeric_limits<int>::max()
                                && vocab_size <= static_cast<size_t>(std::numeric_limits<int>::max()),
                            "packed mask tensor dimensions exceed kernel int32 limits");
    const size_t required_words = (vocab_size + 31) / 32;
    RTP_LLM_CHECK_WITH_INFO(static_cast<size_t>(packed_allow_mask.size(1)) >= required_words,
                            "packed mask width=%lld is smaller than required words=%zu for vocab_size=%zu",
                            static_cast<long long>(packed_allow_mask.size(1)),
                            required_words,
                            vocab_size);
}

void applyPackedMaskLogitsCpuFallback(const torch::Tensor& logits,
                                      const torch::Tensor& packed_allow_mask,
                                      const torch::Tensor& row_indices,
                                      size_t               vocab_size) {
    validatePackedMaskLogitsInputs(logits, packed_allow_mask, row_indices, vocab_size);

    // ROCm and CPU/TPU builds without a native packed-mask kernel fall back to
    // host execution. Work is O(mask_rows * vocab_size) over only the current
    // logits and mask. Blocking copies keep temporary CPU tensors alive until
    // masked logits reach the caller's device.
    auto logits_cpu = contiguousCpuTensor(logits);
    auto mask_cpu   = contiguousCpuTensor(packed_allow_mask);
    auto rows_cpu   = row_indices.defined() ? contiguousCpuTensor(row_indices) : torch::Tensor{};

    const int64_t logits_rows    = logits_cpu.dim() == 1 ? 1 : logits_cpu.size(0);
    const int64_t logits_columns = logits_cpu.dim() == 1 ? logits_cpu.size(0) : logits_cpu.size(1);
    const int64_t mask_rows      = mask_cpu.size(0);
    const int64_t bitmask_words  = mask_cpu.size(1);
    const auto*   mask_data      = mask_cpu.data_ptr<int32_t>();
    const auto*   row_data       = rows_cpu.defined() ? rows_cpu.data_ptr<int32_t>() : nullptr;

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, logits_cpu.scalar_type(), "packedMaskLogitsCpuFallback", [&] {
            auto* logits_data = logits_cpu.data_ptr<scalar_t>();
            for (int64_t compact_row = 0; compact_row < mask_rows; ++compact_row) {
                const int64_t logits_row = row_data == nullptr ? compact_row : row_data[compact_row];
                if (logits_row < 0 || logits_row >= logits_rows) {
                    continue;
                }
                const auto* mask_row        = mask_data + compact_row * bitmask_words;
                auto*       logits_row_data = logits_data + logits_row * logits_columns;
                for (size_t token = 0; token < vocab_size; ++token) {
                    const uint32_t word = static_cast<uint32_t>(mask_row[token / 32]);
                    if ((word & (1u << (token % 32))) == 0u) {
                        logits_row_data[token] = static_cast<scalar_t>(-std::numeric_limits<float>::max());
                    }
                }
            }
        });

    if (logits.data_ptr() != logits_cpu.data_ptr()) {
        logits.copy_(logits_cpu, /*non_blocking=*/false);
    }
}

}  // namespace rtp_llm
