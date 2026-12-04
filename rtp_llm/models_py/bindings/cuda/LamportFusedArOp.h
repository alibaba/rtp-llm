#pragma once

#ifndef USE_PPU

#include <ATen/Tensor.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace rtp_llm {

at::Tensor lamportCreateHandleOp(
    int64_t tp_rank, int64_t tp_size, int64_t device_id, int64_t max_tokens = 128, int64_t max_hidden = 8192);

bool lamportConnectPeersOp(const at::Tensor& all_pkts_cpu, int64_t tp_rank, int64_t tp_size, int64_t device_id);

void lamportDestroyOp();

bool lamportIsReadyOp();

int64_t lamportTpSizeOp();

int64_t lamportSmCountOp();

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> lamportFusedArResNormQuantOp(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps          = 1e-6,
    bool                             return_bf16  = false,
    bool                             scale_ue8m0  = false,
    bool                             plus_one     = false,
    int64_t                          cluster_mode = 0,
    bool                             use_pdl      = true);

}  // namespace rtp_llm

#endif
