#pragma once

#include "rtp_llm/models_py/bindings/cuda/cuda_host_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_recurrent_utils.cuh"
#include "rtp_llm/models_py/bindings/cuda/launch_utils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace rtp_llm {
namespace gdn_fused_recurrent_detail {

template<typename StateT, typename ValT>
struct GdnFusedRecurrentParams {
    const ValT*         q;
    const ValT*         k;
    const ValT*         v;
    const ValT*         z;
    const void*         a_ptr;
    const void*         b_ptr;
    const void*         a_log_ptr;
    const void*         dt_bias_ptr;
    StateT*             ssm_states;
    const int32_t*      block_map;
    const int32_t*      sequence_lengths;
    const void*         norm_weight_ptr;
    c10::Float8_e4m3fn* output_q;
    uint32_t*           output_s;
    ValT*               output_y;
    int32_t             B;
    int32_t             T;
    int32_t             H;
    int32_t             HV;
    int64_t             seq_size_per_block;
    float               q_scale;
    float               norm_eps;
    float               quant_eps;
    bool                is_sigmoid;
    bool                use_qk_l2norm;
    bool                shared_weight;
    ScalarKind          a_kind;
    ScalarKind          b_kind;
    ScalarKind          alog_kind;
    ScalarKind          dt_bias_kind;
    ScalarKind          weight_kind;
    int64_t             stride_qb;
    int64_t             stride_qt;
    int64_t             stride_qh;
    int64_t             stride_kb;
    int64_t             stride_kt;
    int64_t             stride_kh;
    int64_t             stride_vb;
    int64_t             stride_vt;
    int64_t             stride_vh;
    int64_t             stride_zb;
    int64_t             stride_ab;
    int64_t             stride_at;
    int64_t             stride_bb;
    int64_t             stride_bt;
    int64_t             ssm_stride_block;
    int64_t             block_map_stride;
    int64_t             stride_q_row;
    int64_t             stride_y_row;
    int64_t             aligned_M;
};

template<typename StateT, typename ValT, int QUANT_MODE>
void launch_gdn_prefetch(const GdnFusedRecurrentParams<StateT, ValT>& params,
                         dim3                                         grid,
                         int32_t                                      T32,
                         cudaStream_t                                 stream);

template<typename StateT, typename ValT, int QUANT_MODE>
void launch_gdn_split_v(const GdnFusedRecurrentParams<StateT, ValT>& params,
                        float*                                       o_tmp_ptr,
                        int64_t                                      stride_o_row,
                        cudaStream_t                                 stream);

}  // namespace gdn_fused_recurrent_detail
}  // namespace rtp_llm
