#pragma once

#include <ATen/Tensor.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace rtp_llm {

at::Tensor lamport_create_handle(
    int64_t tp_rank, int64_t tp_size, int64_t device_id, int64_t max_tokens = 128, int64_t max_hidden = 8192);

bool lamport_connect_peers(const at::Tensor& all_pkts_cpu, int64_t tp_rank, int64_t tp_size, int64_t device_id);

void lamport_destroy();

bool lamport_is_ready();

int64_t lamport_tp_size();

int64_t lamport_sm_count();

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> lamport_fused_ar_res_norm_quant_cuda(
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
