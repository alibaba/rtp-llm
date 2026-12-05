#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

void paged_short_conv_cold_w4(const at::Tensor&         mixed_qkv,
                              const at::Tensor&         weight,
                              c10::optional<at::Tensor> conv_state,
                              c10::optional<at::Tensor> block_map,
                              const at::Tensor&         cu_seqlens,
                              const at::Tensor&         batch_ptr,
                              const at::Tensor&         token_chunk_offset_ptr,
                              at::Tensor&               output,
                              c10::optional<at::Tensor> aux,
                              c10::optional<at::Tensor> packed_aux,
                              int64_t                   projection_size,
                              int64_t                   page_size,
                              bool                      normalize_qk);
