#ifndef USE_PPU

#include "rtp_llm/models_py/bindings/cuda/LamportFusedArOp.h"

#include "rtp_llm/models_py/bindings/cuda/kernels/lamport_fused_ar_quant.h"

namespace rtp_llm {

at::Tensor lamportCreateHandleOp(
    int64_t tp_rank, int64_t tp_size, int64_t device_id, int64_t max_tokens, int64_t max_hidden) {
    return lamport_create_handle(tp_rank, tp_size, device_id, max_tokens, max_hidden);
}

bool lamportConnectPeersOp(const at::Tensor& all_pkts_cpu, int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    return lamport_connect_peers(all_pkts_cpu, tp_rank, tp_size, device_id);
}

void lamportDestroyOp() {
    lamport_destroy();
}

bool lamportIsReadyOp() {
    return lamport_is_ready();
}

int64_t lamportTpSizeOp() {
    return lamport_tp_size();
}

int64_t lamportSmCountOp() {
    return lamport_sm_count();
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> lamportFusedArResNormQuantOp(
    const at::Tensor&                hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor&                weight,
    double                           eps,
    bool                             return_bf16,
    bool                             scale_ue8m0,
    bool                             plus_one,
    int64_t                          cluster_mode,
    bool                             use_pdl) {
    return lamport_fused_ar_res_norm_quant_cuda(
        hidden_states, residual, weight, eps, return_bf16, scale_ue8m0, plus_one, cluster_mode, use_pdl);
}

}  // namespace rtp_llm

#endif
