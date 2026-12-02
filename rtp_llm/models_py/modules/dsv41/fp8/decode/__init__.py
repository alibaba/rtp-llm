"""DeepSeek-V4.1 FP8 decode-only ops, kernels & metadata.

This subpackage hosts the decode-path pieces — FP8 FlashMLA attention
kernels, compute primitives, and the per-step attention metadata
builder. Strictly **decode-only**: nothing in here touches prefill
code, so PD-disagg can later split prefill/decode services on a clean
cleavage line.

Sub-modules:
- ``compute_qkv`` — per-request Q/KV projection + partial RoPE
  (:func:`.compute_qkv.decode_compute_qkv`).
- ``output_proj`` — fused inv-RoPE + FP8 quant + wo_a einsum + wo_b
  (:func:`.output_proj.decode_output_proj`).
- ``write_swa`` — FP8 SWA pool write wrapper
  (:func:`.write_swa.decode_write_swa_fp8`).
- ``attention_kernels`` — FlashMLA FP8 dispatch helpers
  (``attn_fp8_swa_paged`` / ``attn_fp8_dual_paged``).
- ``fp8_kv_quant_decode_op`` — CUDA ``concat_and_cache_mla("fp8_model1_mla", ...)``
  dispatcher + reference implementations.
- ``fp8_sparse_attn_decode_op`` — ``SparseAttnV4DecodeFp8Op`` wrapper
  around ``flash_mla_with_kvcache`` (sparse FP8 MLA).
- ``pool_slot_mapping`` — per-token pool slot-mapping computation used
  by the metadata builder.
- ``decode_attn_metadata`` — per-step builder for slot mappings,
  block tables, indexer topk buffer.
- ``decode_fmha_impl`` — persistent metadata owner for CUDA graph capture.
- ``global_overlap`` / ``rope_metadata`` — decode overlap and RoPE helpers.
"""
