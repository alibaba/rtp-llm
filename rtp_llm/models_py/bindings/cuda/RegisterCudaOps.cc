#include "rtp_llm/models_py/bindings/cuda/kernels/expert_load.h"
#include "rtp_llm/models_py/bindings/RegisterOps.h"
#include "rtp_llm/models_py/bindings/cuda/RegisterBaseBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/RegisterAttnOpBindings.hpp"
#include "rtp_llm/models_py/bindings/cuda/Bf16GemmOp.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/expert_load.h"

#if defined(ENABLE_FP4)
#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp4_quant.h"
#endif

#include "rtp_llm/models_py/bindings/cuda/kernels/scaled_fp8_quant.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/mtp_target_verify_prepare.h"
#include "rtp_llm/models_py/bindings/common/kernels/moe/ep_utils.h"
#include <c10/cuda/CUDAStream.h>
#include <optional>

namespace rtp_llm {

void registerPyModuleOps(py::module& rtp_ops_m) {
    rtp_ops_m.def("record_expert_load", &recordExpertLoad, py::arg("ids"), py::arg("expert_token_counts"));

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

    auto resolve_d2t = [](const std::optional<torch::Tensor>& d2t, torch::Tensor& holder, const int64_t*& ptr, int64_t& sz) {
        if (d2t.has_value() && d2t->defined() && d2t->numel() > 0) {
            TORCH_CHECK(d2t->is_cuda() && d2t->scalar_type() == torch::kInt64, "d2t_map must be CUDA int64");
            holder = d2t->is_contiguous() ? *d2t : d2t->contiguous(); ptr = holder.data_ptr<int64_t>(); sz = holder.numel();
        }
    };
    rtp_ops_m.def("fast_argmax_int32_into",
        [resolve_d2t](const torch::Tensor& logits, int64_t vocab_limit, torch::Tensor& out_token_ids,
                      torch::Tensor& workspace, const std::optional<torch::Tensor>& d2t_map) {
            TORCH_CHECK(logits.defined() && logits.is_cuda(), "fast_argmax_int32_into: logits must be CUDA");
            const int64_t* dp = nullptr; int64_t ds = 0; torch::Tensor dh; resolve_d2t(d2t_map, dh, dp, ds);
            invokeFastArgmaxInt32Into(logits, vocab_limit, out_token_ids, workspace,
                                      c10::cuda::getCurrentCUDAStream(logits.device().index()).stream(), dp, ds);
        }, py::arg("logits"), py::arg("vocab_limit"), py::arg("out_token_ids"), py::arg("workspace"), py::arg("d2t_map") = std::nullopt);
    rtp_ops_m.def("fast_argmax_with_val_into",
        [](const torch::Tensor& logits, int64_t vocab_limit, int64_t vocab_offset, torch::Tensor& out_packed_local, torch::Tensor& workspace) {
            TORCH_CHECK(logits.defined() && logits.is_cuda(), "fast_argmax_with_val_into: logits must be CUDA");
            invokeFastArgmaxWithValInto(logits, vocab_limit, vocab_offset, out_packed_local, workspace,
                                        c10::cuda::getCurrentCUDAStream(logits.device().index()).stream());
        }, py::arg("logits"), py::arg("vocab_limit"), py::arg("vocab_offset"), py::arg("out_packed_local"), py::arg("workspace"));
    rtp_ops_m.def("reduce_packed_argmax_int32_into",
        [resolve_d2t](const torch::Tensor& packed_gathered, int64_t tp_size, int64_t batch_size,
                      torch::Tensor& out_token_ids, const std::optional<torch::Tensor>& d2t_map) {
            TORCH_CHECK(out_token_ids.defined() && out_token_ids.is_cuda(), "reduce_packed_argmax_int32_into: out_token_ids must be CUDA");
            const int64_t* dp = nullptr; int64_t ds = 0; torch::Tensor dh; resolve_d2t(d2t_map, dh, dp, ds);
            invokeReducePackedArgmaxInt32Into(packed_gathered, tp_size, batch_size, out_token_ids,
                                              c10::cuda::getCurrentCUDAStream(out_token_ids.device().index()).stream(), dp, ds);
        }, py::arg("packed_gathered"), py::arg("tp_size"), py::arg("batch_size"), py::arg("out_token_ids"), py::arg("d2t_map") = std::nullopt);
}

}  // namespace rtp_llm
