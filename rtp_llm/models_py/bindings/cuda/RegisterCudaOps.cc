#include "rtp_llm/models_py/bindings/cuda/kernels/expert_load.h"
#include "rtp_llm/models_py/bindings/RegisterOps.h"
#include "rtp_llm/models_py/bindings/cuda/RegisterBaseBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/RegisterAttnOpBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/Bf16GemmOp.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/custom_all_gather.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/push_reduce_scatter.h"
#if defined(USING_CUDA13) && USING_CUDA13
#include "rtp_llm/models_py/bindings/cuda/kernels/attn_res.h"
#endif

#ifdef RTP_MEGA_TOPK
#include "rtp_llm/models_py/bindings/cuda/kernels/mega_topk.h"
#endif

#if defined(ENABLE_FP4)
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp4_quant.h"
#endif

#include "rtp_llm/models_py/bindings/cuda/kernels/paged_short_conv_cold_w4.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant.h"
#include "rtp_llm/models_py/bindings/common/kernels/moe/ep_utils.h"

namespace rtp_llm {

void registerPyModuleOps(py::module& rtp_ops_m) {
    rtp_ops_m.def("record_expert_load", &recordExpertLoad, py::arg("ids"), py::arg("expert_token_counts"));
    rtp_ops_m.def("is_cuda_fabric_allocation", &is_cuda_fabric_allocation, py::arg("tensor"));
    rtp_ops_m.def("custom_all_gather_staging",
                  &custom_all_gather_staging,
                  py::arg("input"),
                  py::arg("output"),
                  py::arg("workspace"),
                  py::arg("counters"),
                  py::arg("workspace_mc_ptr"),
                  py::arg("rank"),
                  py::arg("blocks"),
                  py::arg("threads"));
    rtp_ops_m.def("custom_all_gather_fp8_staging",
                  &custom_all_gather_fp8_staging,
                  py::arg("values"),
                  py::arg("scales"),
                  py::arg("output_values"),
                  py::arg("output_scales"),
                  py::arg("workspace"),
                  py::arg("counters"),
                  py::arg("workspace_mc_ptr"),
                  py::arg("rank"),
                  py::arg("blocks"),
                  py::arg("threads"));
    rtp_ops_m.def("custom_all_gather_direct",
                  &custom_all_gather_direct,
                  py::arg("input"),
                  py::arg("output"),
                  py::arg("semaphores"),
                  py::arg("output_mc_ptr"),
                  py::arg("semaphore_mc_ptr"),
                  py::arg("rank"),
                  py::arg("blocks"),
                  py::arg("threads"));
    rtp_ops_m.def("custom_all_gather_decode_nvfp4",
                  &custom_all_gather_decode_nvfp4,
                  py::arg("input"),
                  py::arg("workspace"),
                  py::arg("semaphores"),
                  py::arg("output_mc_ptr"),
                  py::arg("semaphore_mc_ptr"),
                  py::arg("rank"),
                  py::arg("blocks"),
                  py::arg("local_rows"),
                  py::arg("entry_barrier") = true);
    rtp_ops_m.def("cuda_stream_capture_id", &cuda_stream_capture_id);
    rtp_ops_m.def("custom_all_gather_transpose",
                  &custom_all_gather_transpose,
                  py::arg("input"),
                  py::arg("output"),
                  py::arg("workspace"),
                  py::arg("semaphores"),
                  py::arg("workspace_mc_ptr"),
                  py::arg("semaphore_mc_ptr"),
                  py::arg("rank"),
                  py::arg("blocks"),
                  py::arg("threads"));
    rtp_ops_m.def("custom_all_gather_fp8_direct",
                  &custom_all_gather_fp8_direct,
                  py::arg("values"),
                  py::arg("scales"),
                  py::arg("output_values"),
                  py::arg("output_scales"),
                  py::arg("semaphores"),
                  py::arg("output_values_mc_ptr"),
                  py::arg("output_scales_mc_ptr"),
                  py::arg("semaphore_mc_ptr"),
                  py::arg("rank"),
                  py::arg("blocks"),
                  py::arg("threads"));
    rtp_ops_m.def("push_reduce_scatter",
                  &push_reduce_scatter,
                  py::arg("input"),
                  py::arg("output"),
                  py::arg("peers"),
                  py::arg("counters"),
                  py::arg("rank"),
                  py::arg("blocks"),
                  py::arg("threads"));

#ifdef RTP_MEGA_TOPK
    rtp_ops_m.def("mega_topk",
                  &mega_topk,
                  py::arg("logits"),
                  py::arg("local_lens"),
                  py::arg("positions"),
                  py::arg("block_table"),
                  py::arg("rows_per_request"),
                  py::arg("kv_page_tokens"),
                  py::arg("output"),
                  py::arg("count"),
                  py::arg("peers"),
                  py::arg("multicast_ptr"),
                  py::arg("epochs"),
                  py::arg("rank"),
                  py::arg("world"),
                  py::arg("k"),
                  py::arg("max_local_kvlen"),
                  py::arg("resident"),
                  py::arg("global_page_tokens") = 0);
    rtp_ops_m.def("mega_topk_resident_clusters", &mega_topk_resident_clusters);
    rtp_ops_m.def("mega_topk_workspace_bytes", &mega_topk_workspace_bytes, py::arg("world"), py::arg("slots"));
#endif

#if defined(USING_CUDA13) && USING_CUDA13
    rtp_ops_m.def("attn_res",
                  &attn_res,
                  "Blackwell AttnRes with optional fused RMSNorm",
                  py::arg("prefix"),
                  py::arg("delta"),
                  py::arg("blocks"),
                  py::arg("norm_weight"),
                  py::arg("qk_weight"),
                  py::arg("output_norm_weight"),
                  py::arg("output"),
                  py::arg("num_blocks"),
                  py::arg("block_write_idx"),
                  py::arg("eps"),
                  py::arg("output_norm_eps"),
                  py::arg("shared_delta")  = py::none(),
                  py::arg("fp8_output")    = py::none(),
                  py::arg("fp8_scales")    = py::none(),
                  py::arg("amax_partials") = py::none(),
                  py::arg("nvfp4_packet")  = py::none(),
                  py::arg("nvfp4_rowwise") = false);
#endif

    rtp_ops_m.def("paged_short_conv_cold_w4",
                  &paged_short_conv_cold_w4,
                  "Vectorized cold-prefill W=4 paged short conv1d with optional Q/K L2Norm",
                  py::arg("mixed_qkv"),
                  py::arg("weight"),
                  py::arg("conv_state"),
                  py::arg("block_map"),
                  py::arg("cu_seqlens"),
                  py::arg("batch_ptr"),
                  py::arg("token_chunk_offset_ptr"),
                  py::arg("output"),
                  py::arg("aux"),
                  py::arg("packed_aux"),
                  py::arg("projection_size"),
                  py::arg("page_size"),
                  py::arg("normalize_qk"));

    rtp_ops_m.def("cublas_gemm_bf16_bf16_fp32",
                  &torch_ext::cublas_gemm_bf16_bf16_fp32,
                  "cuBLAS BF16 x BF16 GEMM with FP32 accumulation and FP32 output",
                  py::arg("input"),
                  py::arg("weight"));
    rtp_ops_m.def("cublas_gemm_bf16_bf16_fp32_packed",
                  &torch_ext::cublas_gemm_bf16_bf16_fp32_packed,
                  "Project contiguous BF16 packet rows into FP32 output columns",
                  py::arg("input"),
                  py::arg("weights"),
                  py::arg("output"));

    rtp_ops_m.def("per_tensor_quant_fp8",
                  &per_tensor_quant_fp8,
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"),
                  py::arg("is_static"));

    rtp_ops_m.def(
        "per_token_quant_fp8", &per_token_quant_fp8, py::arg("input"), py::arg("output_q"), py::arg("output_s"));

#ifdef ENABLE_FP8
    rtp_ops_m.def("rmsnorm_sigmoid_gate_group128_fp8",
                  &rmsnorm_sigmoid_gate_group128_fp8,
                  py::arg("x"),
                  py::arg("gate"),
                  py::arg("weight"),
                  py::arg("out"),
                  py::arg("scale_wire"),
                  py::arg("eps"),
                  py::arg("valid_rows") = std::nullopt);
    rtp_ops_m.def("sigmoid_mul_group128_fp8",
                  &sigmoid_mul_group128_fp8,
                  py::arg("x"),
                  py::arg("gate"),
                  py::arg("out"),
                  py::arg("scale_wire"),
                  py::arg("valid_rows") = std::nullopt);
#endif

    // RTP dense/strided and grouped-expert NVFP4 quantizers.
#if defined(ENABLE_FP4)
#if defined(USING_CUDA13) && USING_CUDA13
    rtp_ops_m.def("nvfp4_quantize",
                  &nvfp4_quantize,
                  py::arg("input"),
                  py::arg("inverse_global_scale"),
                  py::arg("output"),
                  py::arg("output_scale"));
    rtp_ops_m.def("nvfp4_quantize_strided_from_amax",
                  &nvfp4_quantize_strided_from_amax,
                  py::arg("input"),
                  py::arg("amax_partials"),
                  py::arg("output"),
                  py::arg("output_scale"),
                  py::arg("global_scale"),
                  py::arg("compute_amax") = false);
#endif
    rtp_ops_m.def("scaled_fp4_experts_quant",
                  &scaled_fp4_experts_quant_sm100a,
                  py::arg("output"),
                  py::arg("output_scale"),
                  py::arg("input"),
                  py::arg("input_global_scale"),
                  py::arg("input_offset_by_experts"),
                  py::arg("output_scale_offset_by_experts"));

    rtp_ops_m.def("silu_and_mul_scaled_fp4_experts_quant",
                  &silu_and_mul_scaled_fp4_experts_quant_sm100a,
                  py::arg("output"),
                  py::arg("output_scale"),
                  py::arg("input"),
                  py::arg("input_global_scale"),
                  py::arg("mask"),
                  py::arg("use_silu_and_mul"));
#endif

    rtp_ops_m.def("moe_pre_reorder",
                  &moe_pre_reorder,
                  "moe ep permute kernel",
                  py::arg("input"),
                  py::arg("topk_ids"),
                  py::arg("token_expert_indices"),
                  py::arg("expert_map") = py::none(),
                  py::arg("n_expert"),
                  py::arg("n_local_expert"),
                  py::arg("topk"),
                  py::arg("align_block_size") = py::none(),
                  py::arg("permuted_input"),
                  py::arg("expert_first_token_offset"),
                  py::arg("inv_permuted_idx"),
                  py::arg("permuted_idx"));

    rtp_ops_m.def("moe_post_reorder",
                  &moe_post_reorder,
                  "moe ep unpermute kernel",
                  py::arg("permuted_hidden_states"),
                  py::arg("topk_weights"),
                  py::arg("inv_permuted_idx"),
                  py::arg("expert_first_token_offset") = py::none(),
                  py::arg("topk"),
                  py::arg("hidden_states"));

    registerBaseCudaBindings(rtp_ops_m);
    registerAttnOpBindings(rtp_ops_m);
}

}  // namespace rtp_llm
