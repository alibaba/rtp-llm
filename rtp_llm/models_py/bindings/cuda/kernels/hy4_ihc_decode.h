#pragma once

#include <torch/all.h>
#include <cstdint>
#include <optional>

namespace torch_ext {

void hy4_ihc_combine_pre_mix_rmsnorm(int64_t                   op_mode,
                                     const at::Tensor&         aux,
                                     at::Tensor&               res,
                                     const at::Tensor&         post_prev,
                                     std::optional<at::Tensor> post_w_opt,
                                     double                    post_eps,
                                     const at::Tensor&         fn,
                                     const at::Tensor&         scale,
                                     const at::Tensor&         base,
                                     const at::Tensor&         gamma,
                                     at::Tensor&               post_out,
                                     at::Tensor&               hidden_out,
                                     std::optional<at::Tensor> q_fp8_opt,
                                     std::optional<at::Tensor> q_s_opt,
                                     int64_t                   aligned_m,
                                     double                    magnitude,
                                     double                    norm_eps,
                                     double                    hc_eps,
                                     double                    rms_eps,
                                     int64_t                   out_rows,
                                     int64_t                   algo_mode = 0);

bool hy4_ihc_cuda_available(int device_id = -1);

}  // namespace torch_ext
