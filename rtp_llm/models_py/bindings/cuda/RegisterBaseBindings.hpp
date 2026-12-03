#pragma once

#include "rtp_llm/models_py/bindings/common/RtpNorm.h"
#include "rtp_llm/models_py/bindings/common/RtpEmbeddingLookup.h"
#include "rtp_llm/models_py/bindings/common/FusedQKRmsNorm.h"
#include "rtp_llm/models_py/bindings/common/CudaGraphPrefillCopy.h"
#include "rtp_llm/models_py/bindings/cuda/FlashInferMlaParams.h"
#include "rtp_llm/models_py/bindings/cuda/SelectTopkOp.h"
#include "rtp_llm/models_py/bindings/cuda/GroupTopKOp.h"
// RtpProcessGroup is deprecated, use rtp_llm.distribute.collective_torch instead
// #include "rtp_llm/models_py/bindings/common/RtpProcessGroup.h"
#include "rtp_llm/models_py/bindings/cuda/NormUe8m0QuantOp.h"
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
#include "rtp_llm/models_py/bindings/cuda/kernels/fused_rope_fp8_kvcache.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_persistent_topk.h"
#ifndef USE_PPU
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv41_grouped_score_bounds.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/topk_v3.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/topk_v3_tie_break.h"
#endif
#include "rtp_llm/models_py/bindings/cuda/kernels/dsv4_top_k_per_row_prefill.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_bf16.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/deepselect_fp32.h"

using namespace rtp_llm;

namespace torch_ext {

void registerBasicCudaOps(py::module& rtp_ops_m) {
    rtp_ops_m.def("per_token_group_quant_fp8_v3",
                  &rtp_llm::per_token_group_quant_fp8_v3,
                  "V4.1 BF16 group32 E4M3 quantization with packed UE8M0 scales",
                  py::arg("input"),
                  py::arg("output_q"),
                  py::arg("output_s"));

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

    rtp_ops_m.def("fused_silu_mul_per_token_group_quant_fp8_ue8m0",
                  &fused_silu_mul_per_token_group_quant_fp8_ue8m0,
                  "Fused SiLU+mul and UE8M0 blockwise FP8 quantization",
                  py::arg("gate_up"),
                  py::arg("eps")         = 1e-4,
                  py::arg("gate_second") = false);

    rtp_ops_m.def("fused_silu_mul_per_token_group_quant_fp8",
                  &fused_silu_mul_per_token_group_quant_fp8,
                  "Fused SiLU+mul and blockwise FP8 quantization (FP32 or UE8M0 scales)",
                  py::arg("gate_up"),
                  py::arg("eps")         = 1e-4,
                  py::arg("scale_ue8m0") = false);

    rtp_ops_m.def("rms_res_norm_ue8m0_quant",
                  &torch_ext::rms_res_norm_ue8m0_quant,
                  "Fused residual add + RMSNorm + UE8M0 blockwise FP8 quantization",
                  py::arg("hidden_states"),
                  py::arg("residual")      = py::none(),
                  py::arg("weight"),
                  py::arg("eps")           = 1e-6,
                  py::arg("return_bf16")   = false,
                  py::arg("mega_fp8")      = py::none(),
                  py::arg("mega_sf")       = py::none(),
                  py::arg("shared_expert") = py::none(),
                  py::arg("shared_gate")   = py::none());

    rtp_ops_m.def("rms_res_norm_fp8_quant",
                  &torch_ext::rms_res_norm_fp8_quant,
                  "Fused residual add + RMSNorm + blockwise FP8 quantization (FP32 or UE8M0 scales)",
                  py::arg("hidden_states"),
                  py::arg("residual")    = py::none(),
                  py::arg("weight"),
                  py::arg("eps")         = 1e-6,
                  py::arg("return_bf16") = false,
                  py::arg("scale_ue8m0") = false);

    rtp_ops_m.def("rms_norm_gated_ue8m0_quant",
                  &torch_ext::rms_norm_gated_ue8m0_quant,
                  "Fused RMSNorm + gated activation + UE8M0 blockwise FP8 quantization",
                  py::arg("x"),
                  py::arg("gate"),
                  py::arg("weight")     = py::none(),
                  py::arg("eps")        = 1e-6,
                  py::arg("has_norm")   = true,
                  py::arg("is_sigmoid") = false);

    rtp_ops_m.def("rms_norm_gated_fp8_quant",
                  &torch_ext::rms_norm_gated_fp8_quant,
                  "Fused RMSNorm + gated activation + blockwise FP8 quantization (FP32 or UE8M0 scales)",
                  py::arg("x"),
                  py::arg("gate"),
                  py::arg("weight")      = py::none(),
                  py::arg("eps")         = 1e-6,
                  py::arg("has_norm")    = true,
                  py::arg("is_sigmoid")  = false,
                  py::arg("scale_ue8m0") = false);

    rtp_ops_m.def("embedding",
                  &embedding,
                  "Embedding lookup kernel",
                  py::arg("output"),
                  py::arg("input"),
                  py::arg("weight"),
                  py::arg("position_ids")     = py::none(),
                  py::arg("token_type_ids")   = py::none(),
                  py::arg("text_tokens_mask") = py::none());

    rtp_ops_m.def("embedding_bert",
                  &embeddingBert,
                  "EmbeddingBert lookup kernel",
                  py::arg("output"),
                  py::arg("input"),
                  py::arg("weight"),
                  py::arg("combo_position_ids"),
                  py::arg("position_encoding"),
                  py::arg("combo_tokens_type_ids"),
                  py::arg("token_type_embedding"),
                  py::arg("input_embedding_scalar") = 1.0f);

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

    rtp_ops_m.def("fused_rope_fp8_kvcache",
                  &rtp_llm::fused_rope_fp8_kvcache,
                  "Fused RoPE, paged FP8 HND KV cache store, and direct FP8 Q cast",
                  py::arg("qkv"),
                  py::arg("kv_cache"),
                  py::arg("block_tables"),
                  py::arg("seq_lens"),
                  py::arg("cu_seqlens"),
                  py::arg("position_ids"),
                  py::arg("rope_cache"),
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
