#pragma once

#include "rtp_llm/models_py/bindings/common/RtpNorm.h"
#include "rtp_llm/models_py/bindings/common/RtpEmbeddingLookup.h"
#include "rtp_llm/models_py/bindings/common/FusedQKRmsNorm.h"
#include "rtp_llm/models_py/bindings/common/CudaGraphPrefillCopy.h"
#include "rtp_llm/models_py/bindings/common/FusedCopyOp.h"
#include "rtp_llm/models_py/bindings/cuda/FlashInferMlaParams.h"
#include "rtp_llm/models_py/bindings/cuda/SelectTopkOp.h"
#include "rtp_llm/models_py/bindings/cuda/GroupTopKOp.h"
// RtpProcessGroup is deprecated, use rtp_llm.distribute.collective_torch instead
// #include "rtp_llm/models_py/bindings/common/RtpProcessGroup.h"
#include "rtp_llm/models_py/bindings/cuda/PerTokenGroupQuantFp8.h"
#include "rtp_llm/models_py/bindings/cuda/TrtFp8QuantOp.h"
#include "rtp_llm/models_py/bindings/cuda/ReuseKVCacheOp.h"
#include "rtp_llm/models_py/bindings/cuda/MlaKMergeOp.h"
#include "rtp_llm/models_py/bindings/cuda/FastTopkOp.h"
#include "rtp_llm/models_py/bindings/cuda/DebugKernelOp.h"
#include "rtp_llm/models_py/bindings/cuda/UserBuffersOp.h"
#include "rtp_llm/models_py/bindings/cuda/FakeBalanceExpertOp.h"

#include "rtp_llm/models_py/bindings/cuda/kernels/mla_quant_kernel.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/per_token_group_quant_8bit_v3.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_persistent_topk.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/routing_flash.h"
#ifndef USE_PPU
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv41_grouped_score_bounds.h"
#include "rtp_llm/models_py/bindings/cuda/cp_row_gather_op.h"
#include "rtp_llm/models_py/bindings/cuda/ernie55_moe_op.h"
#include "rtp_llm/models_py/bindings/cuda/ernie55_vha_op.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/nvlink_comm_kernels.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/hy4_ihc_decode.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/hy4_indexer_kernels.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/topk_v3.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/topk_v3_tie_break.h"
#endif
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_top_k_per_row_prefill.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_bf16.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_fp32.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/ernie55_mhc_kernels.h"

using namespace rtp_llm;

namespace torch_ext {

void registerBasicCudaOps(py::module& rtp_ops_m) {
    rtp_ops_m.def("per_token_group_quant_fp8_v3",
                  &rtp_llm::per_token_group_quant_fp8_v3,
                  "V4.1 BF16 group32 E4M3 quantization with packed UE8M0 scales",
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"));

    rtp_ops_m.def("try_fused_multimodal_copy_",
                  &tryFusedMultimodalCopy,
                  "Copy one batch of ordered, disjoint GPU features, returning false before writing on a miss.",
                  py::arg("dst"),
                  py::arg("srcs"),
                  py::arg("row_offsets"));
    rtp_ops_m.def("fused_multimodal_copy_",
                  &fusedMultimodalCopy,
                  "Fuse multimodal embedding D2D copies",
                  py::arg("dst"),
                  py::arg("srcs"),
                  py::arg("row_offsets"));
#ifndef USE_PPU
    rtp_ops_m.def("ernie55_situ_glu_prob_fp8_quant_2d",
                  &torch_ext::ernie55_situ_glu_prob_fp8_quant_2d,
                  "ERNIE-5.5 AOT fused SiTU-GLU (+prob) 1x128 UE8M0 FP8 quant (2D contiguous)",
                  py::arg("gate_up"),
                  py::arg("row_probs") = std::nullopt,
                  py::arg("valid_m")   = std::nullopt,
                  py::arg("out_fp8"),
                  py::arg("out_scale"),
                  py::arg("beta")            = 4.0,
                  py::arg("beta_lin")        = std::nullopt,
                  py::arg("eps")             = 1e-10,
                  py::arg("scale_ue8m0")     = true,
                  py::arg("up_col_offset")   = 0,
                  py::arg("size_n")          = 0,
                  py::arg("use_approx_tanh") = false);
    rtp_ops_m.def("ernie55_situ_glu_prob_fp8_quant_masked",
                  &torch_ext::ernie55_situ_glu_prob_fp8_quant_masked,
                  "ERNIE-5.5 AOT fused SiTU-GLU + prob 1x128 UE8M0 FP8 quant (3D masked)",
                  py::arg("gate_up"),
                  py::arg("probs_masked"),
                  py::arg("masked_m"),
                  py::arg("out_fp8"),
                  py::arg("out_scale"),
                  py::arg("beta")            = 4.0,
                  py::arg("beta_lin")        = std::nullopt,
                  py::arg("eps")             = 1e-10,
                  py::arg("scale_ue8m0")     = true,
                  py::arg("up_col_offset")   = 0,
                  py::arg("size_n")          = 0,
                  py::arg("expected_m")      = 0,
                  py::arg("use_approx_tanh") = false);
    rtp_ops_m.def("ernie55_moe_gather_sum_routed",
                  &torch_ext::ernie55_moe_gather_sum_routed,
                  "ERNIE-5.5 AOT MoE gather and sum routed outputs",
                  py::arg("down_out"),
                  py::arg("slot_row_idx"),
                  py::arg("routed_out"));
    rtp_ops_m.def("ernie55_router_topk_norm_rho",
                  &torch_ext::ernie55_router_topk_norm_rho,
                  "ERNIE-5.5 AOT fused split-feature router sigmoid + bias + topk + norm + rho",
                  py::arg("logits_01"),
                  py::arg("expert_bias"),
                  py::arg("rho"),
                  py::arg("probs_out"),
                  py::arg("top_indices_out"),
                  py::arg("topk_norm") = true,
                  py::arg("norm_eps")  = 1e-20);
    rtp_ops_m.def("ernie55_moe_prefill_scatter_tokens",
                  &torch_ext::ernie55_moe_prefill_scatter_tokens,
                  "ERNIE-5.5 AOT MoE prefill token scatter",
                  py::arg("z_fp8"),
                  py::arg("z_scale"),
                  py::arg("probs"),
                  py::arg("local_ids"),
                  py::arg("slot_intra_off"),
                  py::arg("expert_starts"),
                  py::arg("perm_z_fp8"),
                  py::arg("perm_z_scale"),
                  py::arg("perm_probs"),
                  py::arg("slot_row_idx"));
    rtp_ops_m.def("ernie55_moe_prefill_count_and_offset",
                  &torch_ext::ernie55_moe_prefill_count_and_offset,
                  "ERNIE-5.5 AOT MoE prefill expert histogram and deterministic offset",
                  py::arg("top_indices"),
                  py::arg("local_ids"),
                  py::arg("slot_intra_off"),
                  py::arg("expert_counts"),
                  py::arg("expert_start_id"));
    rtp_ops_m.def("ernie55_ensure_situ_lut_g",
                  &torch_ext::ernie55_ensure_situ_lut_g,
                  "Pre-warm ERNIE-5.5 SiTU BF16 LUT outside CUDA Graph capture",
                  py::arg("beta") = 4.0);
#endif
    rtp_ops_m.def("debug_kernel",
                  &debugKernel,
                  "Debug kernel to print 2D data blocks from GPU tensor",
                  py::arg("data"),
                  py::arg("start_row"),
                  py::arg("start_col"),
                  py::arg("m"),
                  py::arg("n"),
                  py::arg("row_len"),  // Will use data.sizes()[1] if 0
                  py::arg("info_id"));

    rtp_ops_m.def("fused_qk_rmsnorm",
                  &FusedQKRMSNorm,
                  "Fused QK RMSNorm kernel",
                  py::arg("IO"),
                  py::arg("q_gamma"),
                  py::arg("k_gamma"),
                  py::arg("layernorm_eps"),
                  py::arg("q_group_num"),
                  py::arg("k_group_num"),
                  py::arg("m"),
                  py::arg("n"),
                  py::arg("norm_size"));

    rtp_ops_m.def("layernorm",
                  &layernorm,
                  "LayerNorm kernel",
                  py::arg("output"),
                  py::arg("input"),
                  py::arg("weight"),
                  py::arg("beta"),
                  py::arg("eps"));

    rtp_ops_m.def("fused_add_layernorm",
                  &fused_add_layernorm,
                  "Fused Add LayerNorm kernel",
                  py::arg("input"),
                  py::arg("residual"),
                  py::arg("bias"),
                  py::arg("weight"),
                  py::arg("beta"),
                  py::arg("eps"));

    rtp_ops_m.def("fused_add_layernorm_quant_fp8",
                  &fused_add_layernorm_quant_fp8,
                  "Fused Add LayerNorm and per-block FP8 UE8M0 quantization",
                  py::arg("input"),
                  py::arg("residual"),
                  py::arg("bias"),
                  py::arg("weight"),
                  py::arg("beta"),
                  py::arg("output"),
                  py::arg("scales"),
                  py::arg("eps"));

    rtp_ops_m.def("fused_bias_add",
                  &fused_bias_add,
                  "In-place fused per-column bias add kernel",
                  py::arg("input"),
                  py::arg("bias"));

    rtp_ops_m.def("fused_bias_gelu",
                  &fused_bias_gelu,
                  "In-place fused bias add and exact GELU kernel",
                  py::arg("input"),
                  py::arg("bias"));

    rtp_ops_m.def("fused_bias_gelu_quant_fp8",
                  &fused_bias_gelu_quant_fp8,
                  "Fused bias add, exact GELU, and per-block FP8 UE8M0 quantization",
                  py::arg("input"),
                  py::arg("bias"),
                  py::arg("output"),
                  py::arg("scales"));

    rtp_ops_m.def("per_token_group_quant_int8",
                  &per_token_group_quant_int8,
                  "Int8 Gemm Per Token Group",
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"),
                  py::arg("group_size"),
                  py::arg("eps"),
                  py::arg("int8_min"),
                  py::arg("int8_max"),
                  py::arg("scale_ue8m0"));

    rtp_ops_m.def("per_token_group_quant_fp8",
                  &per_token_group_quant_fp8,
                  "Fp8 Gemm Per Token Group",
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"),
                  py::arg("group_size"),
                  py::arg("eps"),
                  py::arg("fp8_min"),
                  py::arg("fp8_max"),
                  py::arg("scale_ue8m0"));

    rtp_ops_m.def("per_token_group_quant_fp8_v2",
                  &per_token_group_quant_fp8_v2,
                  "Fp8 Gemm Per Token Group",
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"),
                  py::arg("group_size"),
                  py::arg("eps"),
                  py::arg("fp8_min"),
                  py::arg("fp8_max"),
                  py::arg("scale_ue8m0"),
                  py::arg("fuse_silu_and_mul"),
                  py::arg("masked_m"),
                  py::arg("preserve_silu_mul_rounding") = false);

    rtp_ops_m.def("embedding",
                  &embedding,
                  "Embedding lookup kernel; position_ids and token_type_ids are retained for compatibility and ignored",
                  py::arg("output"),
                  py::arg("input"),
                  py::arg("weight"),
                  py::arg("position_ids")     = py::none(),
                  py::arg("token_type_ids")   = py::none(),
                  py::arg("text_tokens_mask") = py::none());

    rtp_ops_m.def("embedding_bert",
                  &embeddingBert,
                  "EmbeddingBert lookup kernel; text_tokens_mask=0 skips word-embedding lookup for that token",
                  py::arg("output"),
                  py::arg("input"),
                  py::arg("weight"),
                  py::arg("combo_position_ids"),
                  py::arg("position_encoding"),
                  py::arg("combo_tokens_type_ids"),
                  py::arg("token_type_embedding"),
                  py::arg("input_embedding_scalar") = 1.0f,
                  py::arg("text_tokens_mask")       = py::none());

    rtp_ops_m.def("reuse_kv_cache_indexed_batched",
                  &rtp_llm::ReuseKVCacheIndexedBatched,
                  "Reuse KV cache indexed batched kernel",
                  py::arg("final_compressed_kv"),
                  py::arg("final_k_pe"),
                  py::arg("compressed_kv"),
                  py::arg("k_pe"),
                  py::arg("kv_cache_base"),
                  py::arg("reuse_cache_page_indice"),
                  py::arg("batch_reuse_info_vec"),
                  py::arg("qo_indptr"),
                  py::arg("tokens_per_block"));

    rtp_ops_m.def("mla_k_merge",
                  &rtp_llm::MlaKMerge,
                  "Fused kernel to merge k_nope and k_pe efficiently",
                  py::arg("k_out"),
                  py::arg("k_nope"),
                  py::arg("k_pe"));

    // CUDA Graph Copy Kernel Functions
    rtp_ops_m.def("cuda_graph_copy_small2large",
                  &cuda_graph_copy_small2large,
                  "CUDA Graph copy kernel: Small to Large tensor copy",
                  py::arg("input_tensor"),
                  py::arg("output_tensor"),
                  py::arg("batch_size"),
                  py::arg("max_batch_size"),
                  py::arg("max_seq_len"),
                  py::arg("input_lengths"),
                  py::arg("hidden_size"),
                  py::arg("cu_seq_len"));

    rtp_ops_m.def("cuda_graph_copy_large2small",
                  &cuda_graph_copy_large2small,
                  "CUDA Graph copy kernel: Large to Small tensor copy",
                  py::arg("input_tensor"),
                  py::arg("output_tensor"),
                  py::arg("batch_size"),
                  py::arg("max_batch_size"),
                  py::arg("max_seq_len"),
                  py::arg("input_lengths"),
                  py::arg("hidden_size"),
                  py::arg("cu_seq_len"));

    rtp_ops_m.def("fast_topk_v2",
                  &fast_topk_v2,
                  "Fast TopK v2 kernel",
                  py::arg("score"),
                  py::arg("indices"),
                  py::arg("lengths"),
                  py::arg("row_starts") = py::none());

    rtp_ops_m.def("fast_topk_v2_variable",
                  &fast_topk_v2_variable,
                  "Fast TopK v2 kernel with selectable TopK",
                  py::arg("score"),
                  py::arg("indices"),
                  py::arg("lengths"),
                  py::arg("row_starts"),
                  py::arg("top_k"));

    rtp_ops_m.def("fast_topk_transform_fused",
                  &fast_topk_transform_fused,
                  "Fast TopK Transform Fused kernel",
                  py::arg("score"),
                  py::arg("lengths"),
                  py::arg("dst_page_table"),
                  py::arg("src_page_table") = py::none(),
                  py::arg("cu_seqlens_q"),
                  py::arg("row_starts") = py::none());

    rtp_ops_m.def("fast_topk_transform_ragged_fused",
                  &fast_topk_transform_ragged_fused,
                  "Fast TopK Transform Ragged Fused kernel",
                  py::arg("score"),
                  py::arg("lengths"),
                  py::arg("topk_indices_ragged"),
                  py::arg("topk_indices_offset"),
                  py::arg("row_starts") = py::none());

    rtp_ops_m.def("persistent_topk",
                  &persistent_topk,
                  "Persistent TopK kernel",
                  py::arg("logits"),
                  py::arg("lengths"),
                  py::arg("output"),
                  py::arg("workspace"),
                  py::arg("k"),
                  py::arg("max_seq_len"));

    // Vendored from vLLM (csrc/persistent_topk.cuh + csrc/topk.cu @ b55d830).
    // DSv4-specific variant of the radix-select TopK kernel registered above:
    // writes -1 padding past per-row ``lengths`` directly into the output
    // buffer (folds the previous fill_/copy_/masked_fill_ chain). Used by
    // the FP8 indexer decode hot path; see kernels/dsv4_persistent_topk.h.
    rtp_ops_m.def("dsv4_persistent_topk",
                  &dsv4_persistent_topk,
                  "DSv4 persistent radix-select TopK (K∈{512,1024,2048})",
                  py::arg("logits"),
                  py::arg("lengths"),
                  py::arg("output"),
                  py::arg("workspace"),
                  py::arg("k"),
                  py::arg("max_seq_len"));

    // Fused LongCat-2.5 router (vendored meituan flashinfer routing_flash.cuh,
    // single-warp variant): softmax over all experts + correction-bias top-k +
    // identity zero-expert semantics with zero_scale output. E=896 only;
    // returns false for unsupported inputs so the caller falls back to Triton.
    rtp_ops_m.def("longcat_routing_flash",
                  &torch_ext::longcat_routing_flash,
                  "Fused LongCat router (softmax+bias+topk+zero_scale); "
                  "returns false if inputs are outside the E=896 specialization",
                  py::arg("input"),
                  py::arg("correction_bias"),
                  py::arg("topk_indices"),
                  py::arg("topk_weights"),
                  py::arg("zero_scale"),
                  py::arg("num_experts_real"),
                  py::arg("routed_scaling_factor"));

#ifndef USE_PPU
    rtp_ops_m.def("dsv41_grouped_score_bounds",
                  &dsv41_grouped_score_bounds,
                  "Build three planes of score bounds from CPU group descriptors",
                  py::arg("descriptors"),
                  py::arg("positions"),
                  py::arg("requests"),
                  py::arg("key_counts"),
                  py::arg("out"),
                  py::arg("ratio"));
    rtp_ops_m.def("topk_v3",
                  &topk_v3,
                  "DeepSeek V4 decode indexer exact SGLang radix-select TopK",
                  py::arg("logits"),
                  py::arg("lengths"),
                  py::arg("output"),
                  py::arg("workspace"),
                  py::arg("k"),
                  py::arg("max_seq_len"));
    rtp_ops_m.def("topk_v3_tie_break",
                  &topk_v3_tie_break,
                  "GLM5 prefill stable ragged radix-select TopK",
                  py::arg("scores"),
                  py::arg("row_starts"),
                  py::arg("row_ends"),
                  py::arg("output"),
                  py::arg("k"),
                  py::arg("max_seq_len"));

    // DeepGEMM remains the score producer. Consume each group before
    // allocating the next score tile and write K512 directly into its rows.
    rtp_ops_m.def("dsv41_submit_grouped_k512",
                  [](py::function      score,
                     const at::Tensor& q,
                     const at::Tensor& q_scale,
                     const at::Tensor& weights,
                     at::Tensor        output,
                     at::Tensor        workspace,
                     const py::list&   groups,
                     bool              deepselect) {
                      int64_t covered = 0;
                      for (const auto item : groups) {
                          const auto group = py::cast<py::tuple>(item);
                          TORCH_CHECK(group.size() == 8, "invalid grouped K512 descriptor");
                          const auto stop = group[6].cast<int64_t>();
                          TORCH_CHECK(stop > covered && stop <= output.size(0), "invalid grouped K512 rows");
                          covered = stop;
                      }
                      TORCH_CHECK(covered == output.size(0), "grouped K512 does not cover the output");
                      int64_t start = 0;
                      for (const auto item : groups) {
                          const auto group = py::cast<py::tuple>(item);
                          const auto stop  = group[6].cast<int64_t>();
                          const auto width = group[7].cast<int64_t>();
                          const auto rows  = stop - start;
                          auto logits = score(py::make_tuple(q.narrow(0, start, rows), q_scale.narrow(0, start, rows)),
                                              py::make_tuple(group[0], group[1]),
                                              weights.narrow(0, start, rows),
                                              group[2],
                                              group[3],
                                              py::arg("max_seqlen_k")  = width,
                                              py::arg("schedule_meta") = group[5])
                                            .cast<at::Tensor>();
                          const auto visible = group[4].cast<at::Tensor>();
                          auto       target  = output.narrow(0, start, rows);
                          if (deepselect && width % 512 == 0 && width < (1 << 23) && logits.size(1) == width
                              && logits.stride(1) == 1 && logits.stride(0) >= width && logits.stride(0) % 512 == 0
                              && reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0
                              && reinterpret_cast<uintptr_t>(target.data_ptr()) % 32 == 0) {
                              deepselect_bf16_dense(logits, visible, target, true);
                          } else {
                              dsv41_topk_v3_finite(logits, visible, target, workspace, 512, width);
                          }
                          start = stop;
                      }
                  });
    rtp_ops_m.def("dsv41_topk_v3_finite",
                  &dsv41_topk_v3_finite,
                  "DeepSeek V4.1 FP32/BF16 TopK with selected nonfinite entries filtered",
                  py::arg("logits"),
                  py::arg("lengths"),
                  py::arg("output"),
                  py::arg("workspace"),
                  py::arg("k"),
                  py::arg("max_seq_len"));
    rtp_ops_m.def("dsv41_topk_v3_with_reference",
                  &dsv41_topk_v3_with_reference,
                  "Select retained DSV4.1 rows using the original kernel dispatch",
                  py::arg("logits"),
                  py::arg("lengths"),
                  py::arg("output"),
                  py::arg("workspace"),
                  py::arg("k"),
                  py::arg("max_seq_len"),
                  py::arg("reference_rows"),
                  py::arg("reference_width"),
                  py::arg("filter_finite"));
#endif  // !USE_PPU

    // Vendored from vLLM (csrc/sampler.cu::top_k_per_row_prefill).
    // Per-row TopK over [row_starts[r], row_ends[r]); returned indices
    // are relative to row_starts[r], padded with -1 past the per-row
    // valid count. CUDA-only.
    rtp_ops_m.def("deepselect_fp32_available", &deepselect_fp32_available);
    rtp_ops_m.def(
        "deepselect_fp32",
        static_cast<void (*)(const torch::Tensor&, const torch::Tensor&, torch::Tensor&, bool)>(&deepselect_fp32),
        "FP32 K512 DeepSelect for V4.1 prefill",
        py::arg("logits"),
        py::arg("ends"),
        py::arg("output"),
        py::arg("filter_finite") = true);
    rtp_ops_m.def("deepselect_bf16_available", &deepselect_bf16_available);
    rtp_ops_m.def("deepselect_bf16_dense_sorted",
                  &deepselect_bf16_dense_sorted,
                  py::arg("logits"),
                  py::arg("ends"),
                  py::arg("output"));
    rtp_ops_m.def("deepselect_bf16_candidates",
                  &deepselect_bf16_candidates,
                  py::arg("scores"),
                  py::arg("ends"),
                  py::arg("output"));
    rtp_ops_m.def("deepselect_bf16_dense",
                  &deepselect_bf16_dense,
                  py::arg("logits"),
                  py::arg("ends"),
                  py::arg("output"),
                  py::arg("filter_finite") = true);
    rtp_ops_m.def("deepselect_bf16", &deepselect_bf16, py::arg("logits"), py::arg("ends"), py::arg("output"));
    rtp_ops_m.def("dsv4_top_k_per_row_prefill",
                  &dsv4_top_k_per_row_prefill,
                  "Per-row TopK for DSv4 indexer prefill",
                  py::arg("logits"),
                  py::arg("row_starts"),
                  py::arg("row_ends"),
                  py::arg("indices_out"),
                  py::arg("num_rows"),
                  py::arg("stride0"),
                  py::arg("stride1"),
                  py::arg("top_k"),
                  py::arg("force_radix_sort") = false);

    rtp_ops_m.def("ernie55_mhc_decode_epi",
                  &ernie55_mhc_decode_epi,
                  "ERNIE-5.5 mHC Stage-2 RMSNorm + Sinkhorn + FP8 epilogue",
                  py::arg("x"),
                  py::arg("partial"),
                  py::arg("alpha"),
                  py::arg("bias"),
                  py::arg("gamma"),
                  py::arg("normed"),
                  py::arg("fp8_out"),
                  py::arg("scale_out"),
                  py::arg("h_post"),
                  py::arg("h_res"),
                  py::arg("aux_out"),
                  py::arg("aux_col_off"),
                  py::arg("num_splits"),
                  py::arg("sinkhorn_iters"),
                  py::arg("inv_sqrt_k"),
                  py::arg("inv_dim"),
                  py::arg("inv_n"),
                  py::arg("hc_eps"),
                  py::arg("norm_eps"),
                  py::arg("quant_eps"),
                  py::arg("emit_fp8"),
                  py::arg("scale_ue8m0"),
                  py::arg("write_aux"),
                  py::arg("aux_is_f32"),
                  py::arg("use_pdl"));

    rtp_ops_m.def("ernie55_mhc_post_proj_sumsq_singlepass",
                  &ernie55_mhc_post_proj_sumsq_singlepass,
                  "ERNIE-5.5 mHC single-pass prefill Stage-1",
                  py::arg("x"),
                  py::arg("h_res_in"),
                  py::arg("h_post_in"),
                  py::arg("y"),
                  py::arg("mapping"),
                  py::arg("mapping_bmm"),
                  py::arg("out"),
                  py::arg("partial"),
                  py::arg("num_splits"),
                  py::arg("use_pdl"));

    rtp_ops_m.def("indexer_k_quant_and_cache",
                  &rtp_llm::indexer_k_quant_and_cache,
                  "Indexer K quantization and cache kernel",
                  py::arg("k"),
                  py::arg("kv_cache"),
                  py::arg("slot_mapping"),
                  py::arg("quant_block_size"),
                  py::arg("scale_fmt"));

    rtp_ops_m.def("cp_gather_indexer_k_quant_cache",
                  &rtp_llm::cp_gather_indexer_k_quant_cache,
                  "Gather indexer K quantized cache kernel",
                  py::arg("kv_cache"),
                  py::arg("dst_k"),
                  py::arg("dst_scale"),
                  py::arg("block_table"),
                  py::arg("cu_seq_lens"));

    rtp_ops_m.def("cp_gather_and_upconvert_fp8_kv_cache",
                  &rtp_llm::cp_gather_and_upconvert_fp8_kv_cache,
                  "Gather and upconvert FP8 KV cache to BF16 workspace (MLA DeepSeek V3 layout)",
                  py::arg("src_cache"),
                  py::arg("dst_compressed_kv"),
                  py::arg("dst_k_pe"),
                  py::arg("block_table"),
                  py::arg("seq_lens"),
                  py::arg("workspace_starts"),
                  py::arg("batch_size"));

    rtp_ops_m.def("cp_gather_and_upconvert_fp8_kv_cache_padded",
                  &rtp_llm::cp_gather_and_upconvert_fp8_kv_cache_padded,
                  "Read FP8 KV into padded BF16 rows, fusing conversion, scatter and zero fill",
                  py::arg("src_cache"),
                  py::arg("dst_fused"),
                  py::arg("block_table"),
                  py::arg("actual_lens"),
                  py::arg("padded_lens"),
                  py::arg("padded_starts"));
    rtp_ops_m.def("cp_gather_and_upconvert_fp8_kv_cache_v2",
                  &rtp_llm::cp_gather_and_upconvert_fp8_kv_cache_v2,
                  "Gather and upconvert FP8 KV cache to fused BF16 [total_tokens, 576] (vectorized v3)",
                  py::arg("src_cache"),
                  py::arg("dst_fused"),
                  py::arg("block_table"),
                  py::arg("seq_lens"),
                  py::arg("workspace_starts"),
                  py::arg("batch_size"),
                  py::arg("total_tokens"));

    rtp_ops_m.def("concat_and_cache_mla",
                  &rtp_llm::concat_and_cache_mla,
                  "Concat and cache MLA (Multi-Head Latent Attention) kernel",
                  py::arg("kv_c"),
                  py::arg("k_pe"),
                  py::arg("kv_cache"),
                  py::arg("slot_mapping"),
                  py::arg("kv_cache_dtype"),
                  py::arg("scale"));

#ifndef USE_PPU
    rtp_ops_m.def("nvlink_allreduce_1shot_push",
                  &rtp_llm::nvlink_allreduce_1shot_push,
                  "1-shot triple-buffered Lamport push AllReduce",
                  py::arg("input"),
                  py::arg("output"),
                  py::arg("peer_ar_ptrs"),
                  py::arg("ar_epoch_counter"),
                  py::arg("rank"),
                  py::arg("world_size"),
                  py::arg("slot_bytes"));
    rtp_ops_m.def("nvlink_allreduce_2shot_push",
                  &rtp_llm::nvlink_allreduce_2shot_push,
                  "2-shot triple-buffered Lamport push AllReduce",
                  py::arg("input"),
                  py::arg("output"),
                  py::arg("peer_ar_ptrs"),
                  py::arg("ar_epoch_counter"),
                  py::arg("rank"),
                  py::arg("world_size"),
                  py::arg("slot_bytes"));
    rtp_ops_m.def("nvlink_push_allgather_bytes",
                  &rtp_llm::nvlink_push_allgather_bytes,
                  "Bit-exact multi-dtype double-buffered Push-AllGather",
                  py::arg("input"),
                  py::arg("output"),
                  py::arg("peer_ag_ptrs"),
                  py::arg("peer_sem_ptrs"),
                  py::arg("ag_epoch_counter"),
                  py::arg("dst_byte_offsets"),
                  py::arg("rank"),
                  py::arg("world_size"),
                  py::arg("ag_slot_bytes"));
    rtp_ops_m.def("nvlink_push_allgather_packed",
                  &rtp_llm::nvlink_push_allgather_packed,
                  "Fused multi-tensor pack + Push-AllGather + unpack",
                  py::arg("inputs"),
                  py::arg("outputs"),
                  py::arg("peer_ag_ptrs"),
                  py::arg("peer_sem_ptrs"),
                  py::arg("ag_epoch_counter"),
                  py::arg("rank"),
                  py::arg("world_size"),
                  py::arg("ag_slot_bytes"));
    rtp_ops_m.def("nvlink_allreduce_residual_rmsnorm",
                  &rtp_llm::nvlink_allreduce_residual_rmsnorm,
                  "Fused 1-shot Lamport push AllReduce + optional Residual + RMSNorm",
                  py::arg("input"),
                  py::arg("residual"),
                  py::arg("weight"),
                  py::arg("norm_out"),
                  py::arg("residual_out"),
                  py::arg("eps"),
                  py::arg("weight_offset"),
                  py::arg("peer_ar_ptrs"),
                  py::arg("ar_epoch_counter"),
                  py::arg("rank"),
                  py::arg("world_size"),
                  py::arg("slot_bytes"));
    rtp_ops_m.def("ernie55_vha_inv_rope_fp8_quant",
                  &torch_ext::ernie55_vha_inv_rope_fp8_quant,
                  "ERNIE-5.5 fused VHA postmix + inverse RoPE + 1x128 FP8 quant",
                  py::arg("o"),
                  py::arg("vha_mix"),
                  py::arg("freqs_ri"),
                  py::arg("pos_i32"),
                  py::arg("nope_dim"),
                  py::arg("n_groups"),
                  py::arg("q_len_per_freq"),
                  py::arg("eps"),
                  py::arg("is_identity"),
                  py::arg("use_pos_table"),
                  py::arg("scale_ue8m0"),
                  py::arg("group_major_m_buf"),
                  py::arg("out_fp8_gmk")   = py::none(),
                  py::arg("out_scale_gmk") = py::none());
    rtp_ops_m.def("ernie55_vha_inv_rope_bf16",
                  &torch_ext::ernie55_vha_inv_rope_bf16,
                  "ERNIE-5.5 fused VHA postmix + inverse RoPE (BF16 output)",
                  py::arg("o"),
                  py::arg("vha_mix"),
                  py::arg("freqs_ri"),
                  py::arg("nope_dim"),
                  py::arg("q_len_per_freq"),
                  py::arg("is_identity"),
                  py::arg("out") = py::none());
    rtp_ops_m.def("ernie55_vha_sigmoid_gate_mul_fp8_quant",
                  &torch_ext::ernie55_vha_sigmoid_gate_mul_fp8_quant,
                  "ERNIE-5.5 fused VHA postmix + sigmoid gate + 1x128 FP8 quant",
                  py::arg("o"),
                  py::arg("vha_mix"),
                  py::arg("gate_raw"),
                  py::arg("eps"),
                  py::arg("is_identity"),
                  py::arg("scale_ue8m0"),
                  py::arg("out_fp8")   = py::none(),
                  py::arg("out_scale") = py::none());
    rtp_ops_m.def("ernie55_sigmoid_gate_mul_fp8_quant",
                  &torch_ext::ernie55_sigmoid_gate_mul_fp8_quant,
                  "ERNIE-5.5 fused sigmoid gate multiply + 1x128 FP8 quant",
                  py::arg("z_in"),
                  py::arg("gate_raw"),
                  py::arg("k_dim"),
                  py::arg("r_dim"),
                  py::arg("eps"),
                  py::arg("scale_ue8m0"),
                  py::arg("z_is_gmr"),
                  py::arg("out_fp8")   = py::none(),
                  py::arg("out_scale") = py::none());
    rtp_ops_m.def("ernie55_sigmoid_gate_mul_bf16",
                  &torch_ext::ernie55_sigmoid_gate_mul_bf16,
                  "ERNIE-5.5 fused sigmoid gate multiply (BF16 output)",
                  py::arg("z_2d"),
                  py::arg("gate_2d"),
                  py::arg("out") = py::none());
    rtp_ops_m.def("ernie55_h_q_norm_rope",
                  &torch_ext::ernie55_h_q_norm_rope,
                  "ERNIE-5.5 H-layer fused Q RMSNorm + tail-64 forward RoPE",
                  py::arg("q_raw"),
                  py::arg("pos_i32"),
                  py::arg("freqs_ri"),
                  py::arg("norm_eps"));
    rtp_ops_m.def("ernie55_cp_row_gather",
                  &torch_ext::ernie55_cp_row_gather,
                  "ERNIE-5.5 vectorized 128-bit CP row gather",
                  py::arg("src"),
                  py::arg("indices"),
                  py::arg("out") = py::none());
    rtp_ops_m.def("ernie55_h_comp_pool_chunk",
                  &torch_ext::ernie55_h_comp_pool_chunk,
                  "ERNIE-5.5 H-layer fused compressed pool attention + RMSNorm + tail-64 forward RoPE",
                  py::arg("req_start_q_i32"),
                  py::arg("req_prefix_i32"),
                  py::arg("req_seq_end_i32"),
                  py::arg("state_new"),
                  py::arg("comp_norm_w"),
                  py::arg("freqs_ri"),
                  py::arg("state_pool_f32"),
                  py::arg("state_bt"),
                  py::arg("hca_pool_bf16"),
                  py::arg("hca_bt"),
                  py::arg("batch_size"),
                  py::arg("max_new_blocks"),
                  py::arg("st_tpb"),
                  py::arg("st_eb"),
                  py::arg("st_stride_f32"),
                  py::arg("hca_tpb"),
                  py::arg("hca_eb"),
                  py::arg("hca_stride_bf16"),
                  py::arg("norm_eps"));
    rtp_ops_m.def(
        "ernie55_h_comp_pool_write",
        &torch_ext::ernie55_h_comp_pool_write,
        "ERNIE-5.5 H-layer ring decode completed-block compressed pool write + RMSNorm + tail-64 forward RoPE",
        py::arg("req_prefix_i32"),
        py::arg("req_seq_end_i32"),
        py::arg("comp_norm_w"),
        py::arg("freqs_ri"),
        py::arg("state_pool_f32"),
        py::arg("state_bt"),
        py::arg("hca_pool_bf16"),
        py::arg("hca_bt"),
        py::arg("batch_size"),
        py::arg("st_tpb"),
        py::arg("st_eb"),
        py::arg("st_stride_f32"),
        py::arg("hca_tpb"),
        py::arg("hca_eb"),
        py::arg("hca_stride_bf16"),
        py::arg("norm_eps"));
    rtp_ops_m.def("ernie55_padded_copy_2d",
                  &torch_ext::ernie55_padded_copy_2d,
                  "ERNIE-5.5 DSpARK padded 2D int32 copy/zero-fill",
                  py::arg("dst"),
                  py::arg("src"),
                  py::arg("rows"),
                  py::arg("cols"));
    rtp_ops_m.def("ernie55_update_decode_graph_meta",
                  &torch_ext::ernie55_update_decode_graph_meta,
                  "ERNIE-5.5 AOT CUDA graph decode/target-verify metadata update",
                  py::arg("lengths_dev"),
                  py::arg("primary_bt"),
                  py::arg("positions_i32"),
                  py::arg("doc_ids_i32"),
                  py::arg("req_start_q_i32"),
                  py::arg("req_len_q_i32"),
                  py::arg("req_prefix_i32"),
                  py::arg("req_seq_end_i32"),
                  py::arg("h_indices_i32"),
                  py::arg("h_topk_len_i32"),
                  py::arg("d_remote_lens_i32"),
                  py::arg("d_zero_offsets_i32"),
                  py::arg("src_bts"),
                  py::arg("dst_bts"),
                  py::arg("batch_size"),
                  py::arg("src_bs"),
                  py::arg("q_len"),
                  py::arg("h_win_cap"),
                  py::arg("h_req_kv_stride"),
                  py::arg("k_h_pad64"),
                  py::arg("is_target_verify"),
                  py::arg("copy_bt"),
                  py::arg("check_primary_bt_live"));
    rtp_ops_m.def("ernie55_update_draft_prefill_graph_meta",
                  &torch_ext::ernie55_update_draft_prefill_graph_meta,
                  "ERNIE-5.5 AOT CUDA graph draft-prefill metadata update",
                  py::arg("prefix_lengths_dev"),
                  py::arg("input_lengths_dev"),
                  py::arg("primary_bt"),
                  py::arg("positions_i32"),
                  py::arg("doc_ids_i32"),
                  py::arg("req_start_q_i32"),
                  py::arg("req_len_q_i32"),
                  py::arg("req_prefix_i32"),
                  py::arg("req_seq_end_i32"),
                  py::arg("d_remote_lens_i32"),
                  py::arg("d_zero_offsets_i32"),
                  py::arg("src_bts"),
                  py::arg("dst_bts"),
                  py::arg("batch_size"),
                  py::arg("src_bs"),
                  py::arg("q_len"));
    rtp_ops_m.def("ernie55_h_kv_state_write",
                  &torch_ext::ernie55_h_kv_state_write,
                  "Fused H-attention KV norm + RoPE + optional comp APE + optional direct pool write",
                  py::arg("kv_raw"),
                  py::arg("kv_norm_w"),
                  py::arg("comp_raw"),
                  py::arg("comp_ape_f32"),
                  py::arg("pos_ids"),
                  py::arg("doc_ids"),
                  py::arg("req_seq_end"),
                  py::arg("freqs_ri"),
                  py::arg("kv_rot_out"),
                  py::arg("state_out"),
                  py::arg("swa_pool_bf16"),
                  py::arg("swa_bt"),
                  py::arg("state_pool_f32"),
                  py::arg("state_bt"),
                  py::arg("rope_max_len"),
                  py::arg("swa_tpb"),
                  py::arg("swa_eb"),
                  py::arg("swa_blk_stride_bf16"),
                  py::arg("state_tpb"),
                  py::arg("state_eb"),
                  py::arg("state_blk_stride_f32"),
                  py::arg("norm_eps"),
                  py::arg("has_comp"),
                  py::arg("emit_state_out"),
                  py::arg("write_pools_direct"));
    rtp_ops_m.def("ernie55_h_kv_gather",
                  &torch_ext::ernie55_h_kv_gather,
                  "Vectorized H-attention KV table gather from SWA pool, incoming KV, and HCA pool",
                  py::arg("swa_pool_bf16"),
                  py::arg("swa_bt"),
                  py::arg("hca_pool_bf16"),
                  py::arg("hca_bt"),
                  py::arg("kv_write_src"),
                  py::arg("req_start_q"),
                  py::arg("req_len_q"),
                  py::arg("req_prefix"),
                  py::arg("req_seq_end"),
                  py::arg("req_h_tok_base"),
                  py::arg("req_h_blk_base"),
                  py::arg("kv_tbl"),
                  py::arg("batch_size"),
                  py::arg("max_rows"),
                  py::arg("swa_tpb"),
                  py::arg("swa_eb"),
                  py::arg("swa_blk_stride_bf16"),
                  py::arg("hca_tpb"),
                  py::arg("hca_eb"),
                  py::arg("hca_blk_stride_bf16"),
                  py::arg("h_win_cap"),
                  py::arg("h_req_kv_stride"),
                  py::arg("has_comp"),
                  py::arg("is_fixed_stride"));
    rtp_ops_m.def("hy4_ihc_cuda_available",
                  &torch_ext::hy4_ihc_cuda_available,
                  "Whether SM100/SM103 Hy4 iHC fused CUDA kernels are available on target device",
                  py::arg("device_id") = -1);
    rtp_ops_m.def("hy4_ihc_combine_pre_mix_rmsnorm",
                  &torch_ext::hy4_ihc_combine_pre_mix_rmsnorm,
                  "Fused SM100+ Hy4 iHC post-norm/combine + pre-mix + RMSNorm + optional UE8M0",
                  py::arg("op_mode"),
                  py::arg("aux"),
                  py::arg("res"),
                  py::arg("post_prev"),
                  py::arg("post_w_opt"),
                  py::arg("post_eps"),
                  py::arg("fn"),
                  py::arg("scale"),
                  py::arg("base"),
                  py::arg("gamma"),
                  py::arg("post_out"),
                  py::arg("hidden_out"),
                  py::arg("q_fp8_opt"),
                  py::arg("q_s_opt"),
                  py::arg("aligned_m"),
                  py::arg("magnitude"),
                  py::arg("norm_eps"),
                  py::arg("hc_eps"),
                  py::arg("rms_eps"),
                  py::arg("out_rows"),
                  py::arg("algo_mode") = 0);
    rtp_ops_m.def("hy4_indexer_cuda_available",
                  &torch_ext::hy4_indexer_cuda_available,
                  "Whether SM100/SM103 Hy4 indexer CUDA/TMA kernels are available on target device",
                  py::arg("device_id") = -1);
    rtp_ops_m.def("hy4_indexer_cache_update",
                  &torch_ext::hy4_indexer_cache_update,
                  "CUDA-Graph-safe incremental paged group-key cache scan and dirty-block pooler",
                  py::arg("src_flat"),
                  py::arg("table"),
                  py::arg("query_group_index"),
                  py::arg("write_starts_opt"),
                  py::arg("gk_buf"),
                  py::arg("block_tags"),
                  py::arg("pending_need"),
                  py::arg("dirty_list"),
                  py::arg("dirty_meta"),
                  py::arg("wvu_f16"),
                  py::arg("wgu_f16"),
                  py::arg("ape"),
                  py::arg("key_norm"),
                  py::arg("pos_opt"),
                  py::arg("rope_inv_opt"),
                  py::arg("rope_plane_opt"),
                  py::arg("scale_g"),
                  py::arg("eps_v"),
                  py::arg("seq"),
                  py::arg("row_stride"),
                  py::arg("n_blocks"),
                  py::arg("n_groups"),
                  py::arg("weight_sig"),
                  py::arg("force_repool_all") = false);
    rtp_ops_m.def("hy4_pool_groups_rope_cuda",
                  &torch_ext::hy4_pool_groups_rope_cuda,
                  "Persistent SM100+ Tensor-Core Hy4 group pooler + M-RoPE",
                  py::arg("src"),
                  py::arg("table_opt"),
                  py::arg("wvu_f16"),
                  py::arg("wgu_f16"),
                  py::arg("ape"),
                  py::arg("key_norm"),
                  py::arg("g_cos_opt"),
                  py::arg("g_sin_opt"),
                  py::arg("out"),
                  py::arg("scale_g"),
                  py::arg("eps_v"),
                  py::arg("B"),
                  py::arg("n_groups"),
                  py::arg("k_stride"),
                  py::arg("seq"),
                  py::arg("row_stride"),
                  py::arg("n_blocks"));
    rtp_ops_m.def("hy4_tma_mqa_logits_cuda",
                  &torch_ext::hy4_tma_mqa_logits_cuda,
                  "Direct-paged & contiguous SM100+ TMA MQA logits kernel",
                  py::arg("query"),
                  py::arg("keys_buf"),
                  py::arg("table_opt"),
                  py::arg("weights"),
                  py::arg("row_lens"),
                  py::arg("q_cos_opt"),
                  py::arg("q_sin_opt"),
                  py::arg("out"),
                  py::arg("head_scale"),
                  py::arg("B"),
                  py::arg("S"),
                  py::arg("n_groups"),
                  py::arg("seq"),
                  py::arg("skip_oob_fill"),
                  py::arg("algo_mode") = 0);
#endif  // !USE_PPU
}

void registerBaseCudaBindings(py::module& rtp_ops_m) {
    registerBasicCudaOps(rtp_ops_m);
    registerSelectTopkOp(rtp_ops_m);
    registerGroupTopKOp(rtp_ops_m);
    // RtpProcessGroup is deprecated, use rtp_llm.distribute.collective_torch instead
    // registerRtpProcessGroup(rtp_ops_m);
    registerTrtFp8QuantOp(rtp_ops_m);
    registerUserBuffersOp(rtp_ops_m);
    registerFakeBalanceExpertOp(rtp_ops_m);
}

}  // namespace torch_ext
