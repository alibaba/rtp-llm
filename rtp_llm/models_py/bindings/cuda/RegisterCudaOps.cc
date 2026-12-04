#include "rtp_llm/models_py/bindings/cuda/kernels/expert_load.h"
#include "rtp_llm/models_py/bindings/RegisterOps.h"
#include "rtp_llm/models_py/bindings/cuda/RegisterBaseBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/RegisterAttnOpBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/Bf16GemmOp.h"
#include "rtp_llm/models_py/bindings/cuda/NvlinkFusedArOp.h"
#ifndef USE_PPU
#include "rtp_llm/models_py/bindings/cuda/LamportFusedArOp.h"
#endif
#include "rtp_llm/models_py/bindings/common/CpuTpStatus.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/expert_load.h"

#if defined(ENABLE_FP4)
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp4_quant.h"
#endif

#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/draft_embed_norm_quant.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/fp8_splitk_utils.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/causal_conv1d_fused.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/fused_rope_fp8_kvcache.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_fused_recurrent_norm_quant.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_linear_replay_norm_quant.h"
#include "rtp_llm/models_py/bindings/common/kernels/moe/ep_utils.h"

namespace rtp_llm {

void registerPyModuleOps(py::module& rtp_ops_m) {
    rtp_ops_m.def("record_expert_load", &recordExpertLoad, py::arg("ids"), py::arg("expert_token_counts"));
    rtp_ops_m.def("cpu_status_size", &cpu_status_size, py::arg("world_size") = 2);
    rtp_ops_m.def(
        "cpu_status_initialize",
        [](uintptr_t pointer, size_t bytes, int world_size) {
            return cpu_status_initialize(reinterpret_cast<void*>(pointer), bytes, world_size);
        },
        py::arg("pointer"),
        py::arg("bytes"),
        py::arg("world_size") = 2);
    rtp_ops_m.def("cpu_status_break",
                  [](uintptr_t pointer) { return cpu_status_break(reinterpret_cast<void*>(pointer)); });
    rtp_ops_m.def(
        "cpu_status_reduce",
        [](uintptr_t pointer, int rank, uint64_t generation, int local_ok, int timeout_ms) {
            return cpu_status_reduce(reinterpret_cast<void*>(pointer), rank, generation, local_ok, timeout_ms);
        },
        py::call_guard<py::gil_scoped_release>());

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

    rtp_ops_m.def("cublas_gemm_bf16_bf16_fp32_packed",
                  &torch_ext::cublas_gemm_bf16_bf16_fp32_packed,
                  "Project contiguous BF16 packet rows into FP32 output columns",
                  py::arg("input"),
                  py::arg("weights"),
                  py::arg("output"));

    rtp_ops_m.def("skinny_bf16_gemm",
                  &torch_ext::skinny_bf16_gemm,
                  "Split-K MMA skinny-N BF16 GEMM",
                  py::arg("input"),
                  py::arg("weight"),
                  py::arg("sm90_opt") = 0);

    rtp_ops_m.def("per_tensor_quant_fp8",
                  &per_tensor_quant_fp8,
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"),
                  py::arg("is_static"));

    rtp_ops_m.def(
        "per_token_quant_fp8", &per_token_quant_fp8, py::arg("input"), py::arg("output_q"), py::arg("output_s"));

    // NVFP4 mm/quant live in rtp_kernel.nvfp4. Keep the grouped experts
    // quantizers here; they are not part of that port.
#if defined(ENABLE_FP4)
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

    rtp_ops_m.def("fused_rope_qk_rmsnorm_fp8_kvcache",
                  &rtp_llm::fused_rope_qk_rmsnorm_fp8_kvcache,
                  "Fused Q/K RMSNorm, RoPE, paged FP8 HND KV cache store, and direct FP8 Q cast",
                  py::arg("qkv"),
                  py::arg("kv_cache"),
                  py::arg("block_tables"),
                  py::arg("seq_lens")          = py::none(),
                  py::arg("cu_seqlens")        = py::none(),
                  py::arg("position_ids")      = py::none(),
                  py::arg("rope_cache")        = py::none(),
                  py::arg("q_ln_gamma")        = py::none(),
                  py::arg("k_ln_gamma")        = py::none(),
                  py::arg("qk_norm_eps")       = 1e-6,
                  py::arg("qk_norm_plus_one")  = false,
                  py::arg("head_num"),
                  py::arg("kv_head_num"),
                  py::arg("head_dim"),
                  py::arg("page_size"),
                  py::arg("is_prefill"),
                  py::arg("uniform_q_len")     = 1,
                  py::arg("rope_style")        = 1,
                  py::arg("rope_dim")          = 64,
                  py::arg("rope_base")         = 10000.0,
                  py::arg("rope_scale")        = 1.0,
                  py::arg("rope_offset")       = 0,
                  py::arg("rope_index_factor") = 1,
                  py::arg("rope_mrope_dim1")   = 0,
                  py::arg("rope_mrope_dim2")   = 0,
                  py::arg("rope_mrope_dim3")   = 0,
                  py::arg("mrope_interleaved") = true);

    rtp_ops_m.def("draft_embed_dual_norm_ue8m0_quant",
                  &rtp_llm::draft_embed_dual_norm_ue8m0_quant_cuda,
                  "Fused MTP embedding lookup + dual RMSNorm + group FP8 quantization",
                  py::arg("input_ids"),
                  py::arg("embed_weight"),
                  py::arg("hidden_states"),
                  py::arg("embed_norm_weight"),
                  py::arg("hidden_norm_weight"),
                  py::arg("text_tokens_mask") = py::none(),
                  py::arg("eps")              = 1e-6,
                  py::arg("plus_one")         = false,
                  py::arg("scale_ue8m0")      = true);

    rtp_ops_m.def("splitk_repack_ue8m0_scales",
                  &rtp_llm::splitk_repack_ue8m0_scales_cuda,
                  "Repack UE8M0 col-major activation scales for DeepGEMM split-K fp8_einsum",
                  py::arg("x_scales"),
                  py::arg("split_k"),
                  py::arg("num_groups_total"));

    rtp_ops_m.def("splitk_bf16_reduce",
                  &rtp_llm::splitk_bf16_reduce_cuda,
                  "Vectorized FP32-accumulated BF16 reduction over split-K GEMM partials",
                  py::arg("partials"),
                  py::arg("bias") = py::none());

    rtp_ops_m.def("causal_conv1d_silu_scatter_l2norm",
                  &rtp_llm::causal_conv1d_silu_scatter_l2norm_cuda,
                  "Single-pass fused prefill causal_conv1d + SiLU + Q/K/V scatter + Q/K L2Norm",
                  py::arg("x"),
                  py::arg("weight"),
                  py::arg("bias")               = py::none(),
                  py::arg("conv_states")        = py::none(),
                  py::arg("query_start_loc"),
                  py::arg("block_map")          = py::none(),
                  py::arg("prefix_lengths")     = py::none(),
                  py::arg("seq_size_per_block") = 0,
                  py::arg("num_k_heads"),
                  py::arg("num_v_heads"),
                  py::arg("head_k_dim"),
                  py::arg("head_v_dim"),
                  py::arg("eps")                = 1e-6);

    rtp_ops_m.def("gdn_fused_recurrent_norm_quant",
                  &rtp_llm::gdn_fused_recurrent_norm_quant_cuda,
                  "Cooperative GDN decode recurrence + gated RMSNorm + optional FP8 quant",
                  py::arg("q"),
                  py::arg("k"),
                  py::arg("v"),
                  py::arg("z"),
                  py::arg("a"),
                  py::arg("b"),
                  py::arg("a_log"),
                  py::arg("dt_bias"),
                  py::arg("ssm_states"),
                  py::arg("block_map"),
                  py::arg("sequence_lengths"),
                  py::arg("norm_weight"),
                  py::arg("seq_size_per_block"),
                  py::arg("scale")                = 0.0,
                  py::arg("norm_eps")             = 1e-6,
                  py::arg("is_sigmoid")           = false,
                  py::arg("output_ue8m0")         = true,
                  py::arg("use_qk_l2norm")        = true,
                  py::arg("output_fp32_scale")    = false,
                  py::arg("sm90_split_occupancy") = false);

    rtp_ops_m.def("gdn_linear_replay_norm_quant",
                  &rtp_llm::gdn_linear_replay_norm_quant_cuda,
                  "Fused PDL GDN linear-replay anchor rebuild, conv1d, verify recurrence, norm, and UE8M0 quant",
                  py::arg("mixed_qkv"),
                  py::arg("z"),
                  py::arg("a"),
                  py::arg("b"),
                  py::arg("conv_weights"),
                  py::arg("a_log"),
                  py::arg("dt_bias"),
                  py::arg("norm_weight"),
                  py::arg("ssm_states"),
                  py::arg("conv_states"),
                  py::arg("k_log"),
                  py::arg("u_log"),
                  py::arg("g_log"),
                  py::arg("conv_inputs"),
                  py::arg("slot_ids"),
                  py::arg("source_block_ids"),
                  py::arg("dest_block_ids"),
                  py::arg("prev_accept_lengths"),
                  py::arg("history_valid_lengths"),
                  py::arg("init_kinds"),
                  py::arg("num_k_heads"),
                  py::arg("num_v_heads"),
                  py::arg("head_dim"),
                  py::arg("scale")         = 0.0,
                  py::arg("norm_eps")      = 1e-6,
                  py::arg("is_sigmoid")    = false,
                  py::arg("output_ue8m0")  = true,
                  py::arg("use_qk_l2norm") = true);

    rtp_ops_m.def("nvlink_ar_create_handle",
                  &rtp_llm::nvlinkArCreateHandleOp,
                  "Allocate local CUDA IPC workspace for NVLink fused AllReduce+Norm+Quant",
                  py::arg("tp_rank"),
                  py::arg("tp_size"),
                  py::arg("device_id"));

    rtp_ops_m.def("nvlink_ar_connect_peers",
                  &rtp_llm::nvlinkArConnectPeersOp,
                  "Map peer CUDA IPC handles for NVLink fused AllReduce+Norm+Quant",
                  py::arg("all_handles_u8"),
                  py::arg("tp_rank"),
                  py::arg("tp_size"),
                  py::arg("device_id"));

    rtp_ops_m.def("nvlink_ar_destroy",
                  &rtp_llm::nvlinkArDestroyOp,
                  "Release NVLink fused AllReduce CUDA IPC workspace and peer handles");

    rtp_ops_m.def("nvlink_ar_is_ready",
                  &rtp_llm::nvlinkArIsReadyOp,
                  "Return whether NVLink fused AllReduce IPC workspace is connected");

    rtp_ops_m.def("nvlink_fused_ar_res_norm_quant",
                  &rtp_llm::nvlinkFusedArResNormQuantOp,
                  "1-shot NVLink P2P fused AllReduce + ResidualAdd + RMSNorm + Dynamic 1x128 FP8 quant",
                  py::arg("hidden_states"),
                  py::arg("residual")    = py::none(),
                  py::arg("weight"),
                  py::arg("eps")         = 1e-6,
                  py::arg("return_bf16") = false,
                  py::arg("scale_ue8m0") = false,
                  py::arg("plus_one")    = false);

    rtp_ops_m.def("nvlink_argmax_allgather",
                  &rtp_llm::nvlinkArgmaxAllgatherOp,
                  "Gather packed [2, B] int32 argmax candidates across TP ranks via NVLink IPC",
                  py::arg("packed_local"),
                  py::arg("packed_gathered") = py::none());

#ifndef USE_PPU
    rtp_ops_m.def("lamport_create_handle",
                  &rtp_llm::lamportCreateHandleOp,
                  "Allocate local CUDA IPC workspace for Lamport fused AllReduce+Norm+Quant",
                  py::arg("tp_rank"),
                  py::arg("tp_size"),
                  py::arg("device_id"),
                  py::arg("max_tokens") = 128,
                  py::arg("max_hidden") = 8192);

    rtp_ops_m.def("lamport_connect_peers",
                  &rtp_llm::lamportConnectPeersOp,
                  "Map peer CUDA IPC handles for Lamport fused AllReduce+Norm+Quant",
                  py::arg("all_pkts_cpu"),
                  py::arg("tp_rank"),
                  py::arg("tp_size"),
                  py::arg("device_id"));

    rtp_ops_m.def("lamport_destroy",
                  &rtp_llm::lamportDestroyOp,
                  "Release Lamport fused AllReduce CUDA IPC workspace and peer handles");

    rtp_ops_m.def("lamport_is_ready",
                  &rtp_llm::lamportIsReadyOp,
                  "Return whether Lamport fused AllReduce IPC workspace is connected");

    rtp_ops_m.def("lamport_tp_size",
                  &rtp_llm::lamportTpSizeOp,
                  "Return configured Lamport TP size");

    rtp_ops_m.def("lamport_sm_count",
                  &rtp_llm::lamportSmCountOp,
                  "Return SM count of Lamport device");

    rtp_ops_m.def("lamport_fused_ar_res_norm_quant",
                  &rtp_llm::lamportFusedArResNormQuantOp,
                  "1-shot Lamport P2P fused AllReduce + ResidualAdd + RMSNorm + Dynamic 1x128 FP8 quant",
                  py::arg("hidden_states"),
                  py::arg("residual")     = py::none(),
                  py::arg("weight"),
                  py::arg("eps")          = 1e-6,
                  py::arg("return_bf16")  = false,
                  py::arg("scale_ue8m0")  = false,
                  py::arg("plus_one")     = false,
                  py::arg("cluster_mode") = 0,
                  py::arg("use_pdl")      = true);
#endif

    registerBaseCudaBindings(rtp_ops_m);
    registerAttnOpBindings(rtp_ops_m);
}

}  // namespace rtp_llm
