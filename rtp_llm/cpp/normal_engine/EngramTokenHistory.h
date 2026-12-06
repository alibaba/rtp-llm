#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "absl/status/status.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"

namespace rtp_llm {

// Each row is [current, previous, previous-2, previous-3]. Explicit history
// makes CP boundaries, prefix reuse, PD handover and speculative rollback
// independent of a worker-local token cache.
inline void fillEngramTokenWindows(
    const int32_t* history, size_t history_size, int start_position, size_t token_count, int32_t* output) {
    if (start_position < 0 || static_cast<size_t>(start_position) + token_count > history_size) {
        throw std::invalid_argument("Engram token window exceeds complete request history");
    }
    for (size_t row = 0; row < token_count; ++row) {
        for (int lag = 0; lag < 4; ++lag) {
            const int position    = start_position + static_cast<int>(row) - lag;
            output[row * 4 + lag] = position >= 0 ? history[position] : -1;
        }
    }
}

inline void fillEngramTokenWindows(const std::vector<int32_t>& history,
                                   int                         start_position,
                                   size_t                      token_count,
                                   int32_t*                    output) {
    fillEngramTokenWindows(history.data(), history.size(), start_position, token_count, output);
}

// Resolve multimodal prompt positions into semantic vocabulary IDs (when
// mm_extra_input carries per-media int32 semantic IDs, or when PD Prefill
// delivered the resolved 4-token prompt tail via engram_prompt_tail) or -1
// sentinel (when text_tokens_mask marks non-text slots outside PD Remote ViT).
// Uses prompt-absolute fields on generateInput() so prefix reuse and chunked
// prefill stay aligned with completeTokenIdsVec().
inline absl::Status fillSemanticEngramTokenWindows(const GenerateStream& stream,
                                                   int                   batch_index,
                                                   int                   start_position,
                                                   size_t                token_count,
                                                   int32_t*              output) {
    const auto* history_ptr  = stream.getCompleteTokenIds()->data(batch_index);
    const auto  history_size = static_cast<size_t>(stream.seqLength());
    if (start_position < 0 || static_cast<size_t>(start_position) + token_count > history_size) {
        return absl::InvalidArgumentError("Engram token window exceeds complete request history");
    }
    if (token_count == 0) {
        return absl::OkStatus();
    }

    const auto& gen_input       = stream.generateInput();
    const bool  has_extra       = gen_input && gen_input->mm_extra_input.has_value()
                                  && !gen_input->mm_extra_input->empty();
    const bool  has_prompt_tail = stream.hasEngramPromptTail();
    const bool  has_mask        = gen_input && gen_input->text_tokens_mask.has_value()
                                  && gen_input->text_tokens_mask->defined()
                                  && gen_input->text_tokens_mask->numel() > 0;
    if (!has_extra && !has_prompt_tail && !has_mask) {
        fillEngramTokenWindows(history_ptr, history_size, start_position, token_count, output);
        return absl::OkStatus();
    }

    const int            win_start = std::max(0, start_position - 3);
    const int            win_end   = start_position + static_cast<int>(token_count);
    std::vector<int32_t> window_tokens(history_ptr + win_start, history_ptr + win_end);

    if (has_extra) {
        const auto&         extra   = *gen_input->mm_extra_input;
        const torch::Tensor mm_locs = stream.multimodalLocations();
        if (!mm_locs.defined() || mm_locs.numel() != static_cast<int64_t>(extra.size())) {
            return absl::InvalidArgumentError(
                "semantic Engram token windows require mm_locs ("
                + std::to_string(mm_locs.defined() ? mm_locs.numel() : -1L)
                + ") to match mm_extra_input (" + std::to_string(extra.size()) + ")");
        }
        auto locs_cpu = (mm_locs.is_cuda() ? mm_locs.cpu() : mm_locs).contiguous();
        if (locs_cpu.scalar_type() != torch::kInt32) {
            locs_cpu = locs_cpu.to(torch::kInt32).contiguous();
        }
        const auto* locs_ptr = locs_cpu.data_ptr<int32_t>();
        for (size_t i = 0; i < extra.size(); ++i) {
            const auto& ids = extra[i];
            if (!ids.defined() || ids.dim() != 1 || ids.scalar_type() != torch::kInt32) {
                return absl::InvalidArgumentError(
                    "semantic Engram mm_extra_input[" + std::to_string(i) + "] must be a 1-D int32 tensor");
            }
            const int loc = locs_ptr[i];
            const int len = static_cast<int>(ids.numel());
            const int lo  = std::max(win_start, loc);
            const int hi  = std::min(win_end, loc + len);
            if (lo < hi) {
                auto        ids_cpu = (ids.is_cuda() ? ids.cpu() : ids).contiguous();
                const auto* ids_ptr = ids_cpu.data_ptr<int32_t>();
                for (int pos = lo; pos < hi; ++pos) {
                    window_tokens[pos - win_start] = ids_ptr[pos - loc];
                }
            }
        }
    } else if (has_prompt_tail) {
        const auto& tail = stream.getEngramPromptTail();
        if (tail.size() != 4) {
            return absl::InvalidArgumentError(
                "semantic Engram prompt tail must have 4 entries, got " + std::to_string(tail.size()));
        }
        const int prompt_len  = stream.inputLength();
        const int prompt_end  = std::min(win_end, prompt_len);
        const int tail_origin = prompt_len - static_cast<int>(tail.size());
        if (win_start < prompt_end) {
            if (win_start < tail_origin) {
                return absl::InvalidArgumentError(
                    "semantic Engram prompt tail (origin=" + std::to_string(tail_origin)
                    + ", prompt_len=" + std::to_string(prompt_len)
                    + ") does not cover window start " + std::to_string(win_start));
            }
            for (int pos = win_start; pos < prompt_end; ++pos) {
                window_tokens[pos - win_start] = tail[pos - tail_origin];
            }
        }
    } else if (has_mask) {
        const bool pd_remote_vit_decode = !stream.isContextStream()
                                          && stream.resourceContext().role_type == RoleType::DECODE
                                          && gen_input->generate_config
                                          && gen_input->generate_config->pd_separation
                                          && gen_input->multimodal_token_layout.has_value();
        auto mask_cpu =
            (gen_input->text_tokens_mask->is_cuda() ? gen_input->text_tokens_mask->cpu() : *gen_input->text_tokens_mask)
                .contiguous();
        if (mask_cpu.scalar_type() != torch::kInt32) {
            mask_cpu = mask_cpu.to(torch::kInt32).contiguous();
        }
        const auto* mask_ptr = mask_cpu.data_ptr<int32_t>();
        const int   mask_end = std::min(win_end, static_cast<int>(mask_cpu.numel()));
        for (int pos = win_start; pos < mask_end; ++pos) {
            if (mask_ptr[pos] == 0) {
                if (pd_remote_vit_decode) {
                    return absl::InvalidArgumentError(
                        "PD Remote ViT decode engram window overlaps multimodal prompt at position "
                        + std::to_string(pos) + " without semantic engram_prompt_tail from Prefill");
                }
                window_tokens[pos - win_start] = -1;
            }
        }
    }

    for (size_t row = 0; row < token_count; ++row) {
        for (int lag = 0; lag < 4; ++lag) {
            const int position    = start_position + static_cast<int>(row) - lag;
            output[row * 4 + lag] = position >= 0 ? window_tokens[position - win_start] : -1;
        }
    }
    return absl::OkStatus();
}

inline absl::Status fillSemanticEngramTokenWindows(const GenerateStreamPtr& stream,
                                                   int                      batch_index,
                                                   int                      start_position,
                                                   size_t                   token_count,
                                                   int32_t*                 output) {
    return fillSemanticEngramTokenWindows(*stream, batch_index, start_position, token_count, output);
}

// A verify block begins at the anchor. Its candidate rows override request
// history, including positions beyond the ultimately accepted prefix.
inline void extendEngramVerifyWindows(const int32_t* anchor_window,
                                      const int32_t* verify_tokens,
                                      size_t         verify_width,
                                      int32_t*       output) {
    for (size_t row = 0; row < verify_width; ++row) {
        for (int lag = 0; lag < 4; ++lag) {
            const int source      = static_cast<int>(row) - lag;
            output[row * 4 + lag] = source >= 0 ? verify_tokens[source] : anchor_window[-source];
        }
    }
}

}  // namespace rtp_llm
