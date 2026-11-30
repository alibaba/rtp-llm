#pragma once

#include <ATen/Tensor.h>

#include <cstdint>
#include <optional>
#include <tuple>

namespace rtp_llm {

at::Tensor nvlinkArCreateHandleOp(int64_t tp_rank, int64_t tp_size, int64_t device_id);
bool       nvlinkArConnectPeersOp(const at::Tensor& all_handles_u8,
                                  int64_t           tp_rank,
                                  int64_t           tp_size,
                                  int64_t           device_id);
void       nvlinkArDestroyOp();
bool       nvlinkArIsReadyOp();
uintptr_t  nvlinkIpcArgmaxGatherFnPtrOp();

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> nvlinkFusedArResNormQuantOp(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps         = 1e-6,
    bool                             return_bf16 = false,
    bool                             scale_ue8m0 = false,
    bool                             plus_one    = false);

at::Tensor nvlinkArgmaxAllgatherOp(const at::Tensor&                  packed_local,
                                   const std::optional<at::Tensor>& packed_gathered = std::nullopt);

}  // namespace rtp_llm
