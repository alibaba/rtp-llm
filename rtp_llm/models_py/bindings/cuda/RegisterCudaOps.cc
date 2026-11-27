#include "rtp_llm/models_py/bindings/RegisterOps.h"
#include "rtp_llm/models_py/bindings/cuda/RegisterBaseBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/RegisterAttnOpBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/Bf16GemmOp.h"
#include "rtp_llm/models_py/bindings/common/CpuTpStatus.h"
#if !defined(USE_PPU)
#include "rtp_llm/models_py/bindings/cuda/kernels/head_ipc_gather.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/tp2_ar_hc_fused.h"
#endif

#if defined(ENABLE_FP4)
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp4_quant.h"
#endif

#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant.h"
#include "rtp_llm/models_py/bindings/common/kernels/moe/ep_utils.h"

namespace rtp_llm {

void registerPyModuleOps(py::module& rtp_ops_m) {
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
#if !defined(USE_PPU)
    rtp_ops_m.def("head_ipc_meta_size", &headIpcMetaSize);
    rtp_ops_m.def("head_ipc_argmax_meta_size", &headIpcArgmaxMetaSize);
    rtp_ops_m.def("head_ipc_argmax_buffer_size", &headIpcArgmaxBufferSize);
    rtp_ops_m.def(
        "head_ipc_gather", &headIpcGather, py::arg("input"), py::arg("buffers"), py::arg("signals"), py::arg("rank"));
    rtp_ops_m.def("head_ipc_argmax",
                  &headIpcArgmax,
                  py::arg("input"),
                  py::arg("buffers"),
                  py::arg("signals"),
                  py::arg("rank"),
                  py::arg("valid_vocab_size") = 0);
    rtp_ops_m.def("head_ipc_close", &headIpcClose, py::arg("pointers"), py::arg("rank"));

    rtp_ops_m.def("tp2_ar_hc_meta_size", &tp2ArHcMetaSize);
    rtp_ops_m.def("tp2_ar_hc_buffer_size", &tp2ArHcBufferSize, py::arg("max_single_rows") = 12288);
    rtp_ops_m.def("tp2_ar_hc_lamport_buffer_size", &tp2ArHcLamportBufferSize, py::arg("max_lamport_rows") = 1024);
    rtp_ops_m.def("tp2_ar_hc_init_lamport_buffer",
                  &tp2ArHcInitLamportBuffer,
                  py::arg("buffer_ptr"),
                  py::arg("buffer_bytes"));
    rtp_ops_m.def("tp2_p2p_gather_buffer_size", &tp2P2pGatherBufferSize, py::arg("max_single_rows") = 12288);
    rtp_ops_m.def("tp2_p2p_all_gather",
                  &tp2P2pAllGather,
                  py::arg("shard"),
                  py::arg("buffers"),
                  py::arg("signals"),
                  py::arg("rank"),
                  py::arg("enable_pdl"),
                  py::arg("buffer_bytes") = 0);
    rtp_ops_m.def("tp2_ar_hc_inject_norm",
                  &tp2ArHcInjectNorm,
                  py::arg("hyper_x"),
                  py::arg("local_sub"),
                  py::arg("gates"),
                  py::arg("gamma"),
                  py::arg("buffers"),
                  py::arg("signals"),
                  py::arg("rank"),
                  py::arg("eps"),
                  py::arg("packed_dual"),
                  py::arg("collect_amax"),
                  py::arg("enable_pdl"),
                  py::arg("buffer_bytes")         = 0,
                  py::arg("lamport_buffers")      = std::vector<int64_t>{},
                  py::arg("lamport_buffer_bytes") = 0);
    rtp_ops_m.def("tp2_ar_hc_inject_only",
                  &tp2ArHcInjectOnly,
                  py::arg("hyper_x"),
                  py::arg("local_sub"),
                  py::arg("gates"),
                  py::arg("buffers"),
                  py::arg("signals"),
                  py::arg("rank"),
                  py::arg("packed_dual"),
                  py::arg("enable_pdl"),
                  py::arg("buffer_bytes")         = 0,
                  py::arg("lamport_buffers")      = std::vector<int64_t>{},
                  py::arg("lamport_buffer_bytes") = 0);
    rtp_ops_m.def("tp2_ar_hc_inject_norm_ep_gather",
                  &tp2ArHcInjectNormEpGather,
                  py::arg("hyper_x"),
                  py::arg("down_out"),
                  py::arg("shared_out"),
                  py::arg("topk_ids"),
                  py::arg("topk_weights"),
                  py::arg("gates"),
                  py::arg("gamma"),
                  py::arg("lamport_buffers"),
                  py::arg("signals"),
                  py::arg("rank"),
                  py::arg("global_start"),
                  py::arg("num_local"),
                  py::arg("eps"),
                  py::arg("collect_amax"),
                  py::arg("enable_pdl"),
                  py::arg("lamport_buffer_bytes"));
    rtp_ops_m.def("tp2_ar_hc_inject_only_ep_gather",
                  &tp2ArHcInjectOnlyEpGather,
                  py::arg("hyper_x"),
                  py::arg("down_out"),
                  py::arg("shared_out"),
                  py::arg("topk_ids"),
                  py::arg("topk_weights"),
                  py::arg("gates"),
                  py::arg("lamport_buffers"),
                  py::arg("signals"),
                  py::arg("rank"),
                  py::arg("global_start"),
                  py::arg("num_local"),
                  py::arg("enable_pdl"),
                  py::arg("lamport_buffer_bytes"));
#endif

    rtp_ops_m.def("cublas_gemm_bf16_bf16_fp32",
                  &torch_ext::cublas_gemm_bf16_bf16_fp32,
                  "cuBLAS BF16 x BF16 GEMM with FP32 accumulation and FP32 output",
                  py::arg("input"),
                  py::arg("weight"));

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

    registerBaseCudaBindings(rtp_ops_m);
    registerAttnOpBindings(rtp_ops_m);
}

}  // namespace rtp_llm
