#include "rtp_llm/models_py/bindings/cuda/NvlinkFusedArOp.h"

#include "rtp_llm/models_py/bindings/cuda/kernels/nvlink_fused_ar_norm_quant.h"

namespace rtp_llm {

at::Tensor nvlinkArCreateHandleOp(int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    return nvlink_ar_create_handle(tp_rank, tp_size, device_id);
}

bool nvlinkArConnectPeersOp(const at::Tensor& all_handles_u8, int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    return nvlink_ar_connect_peers(all_handles_u8, tp_rank, tp_size, device_id);
}

void nvlinkArDestroyOp() {
    nvlink_ar_destroy();
}

bool nvlinkArIsReadyOp() {
    return nvlink_ar_is_ready();
}

uintptr_t nvlinkIpcArgmaxGatherFnPtrOp() {
    return nvlink_ipc_argmax_gather_fn_ptr();
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> nvlinkFusedArResNormQuantOp(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps,
    bool                             return_bf16,
    bool                             scale_ue8m0,
    bool                             plus_one) {
    return nvlink_fused_ar_res_norm_quant_cuda(
        hidden_states, residual, weight, eps, return_bf16, scale_ue8m0, plus_one);
}

at::Tensor nvlinkArgmaxAllgatherOp(const at::Tensor&                  packed_local,
                                   const std::optional<at::Tensor>& packed_gathered) {
    return nvlink_argmax_allgather_cuda(packed_local, packed_gathered);
}

}  // namespace rtp_llm
