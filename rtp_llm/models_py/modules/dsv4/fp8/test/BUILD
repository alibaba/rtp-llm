load("//rtp_llm/models_py/modules/dsv4/test:defs.bzl", "dsv4_py_test", "dsv4_py_test_group", "dsv4_sm100_py_test", "dsv4_sm120_py_test")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

package(default_visibility = ["//visibility:public"])

_CUDA13_ONLY = select({
    "@//:using_cuda13_x86": [],
    "@//:using_cuda13_arm": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

_DSV4_FP8_TEST_DEPS = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
    "//rtp_llm:testlib",
]

# Numerical kernels and the associated metadata/pool boundary regressions.
_GPU_TESTS = [
    "test_bf16_gemm_fp32",
    "test_compressor_disable_raw_path",
    "test_compressor_forward_flat_input",
    "test_compressor_fp8_per_token",
    "test_compressor_prepare_metadata_varlen",
    "test_compressor_raw_dispatch",
    "test_compressor_state_pool_cpu",
    "test_compressor_varlen_raw_path",
    "test_decode_swa_write",
    "test_dsv4_persistent_topk",
    "test_topk_v3",
    "test_indexer_topk_v3_routing",
    "test_dsv4_top_k_per_row_prefill",
    "test_fused_compressor_meta_triton",
    "test_ring_write_mask",
    "test_fp8_mqa_prefill_indexer_score",
    "test_fp8_paged_indexer_score",
    "test_indexer_compute_q_flat_input",
    "test_indexer_fp8_prefill_chain",
    "test_indexer_fp8_prefill_meta",
    "test_indexer_fp8_quant_triton",
    "test_indexer_fp8_score",
    "test_indexer_q_fp8_quant",
    "test_swa_combine_topk",
    "test_swa_cp_packed_gather_triton",
    "test_swa_dequant_large_stride",
    "test_swa_fp8_kv_roundtrip",
    "test_swa_prefill_gather_lens",
    "test_swa_prefill_varlen",
    "test_swa_slot_mapping",
    "test_swa_topk_meta_triton",
    "test_workspace_prefill_varlen",
    "test_no_recompile",
    "test_decode_attn_metadata_start_pos",
    "test_flash_mla_decode_kernel_layout",
    "test_fused_decode_meta_comprehensive",
    "test_compressor_start_finish_prefill",
    "test_pool_slot_mapping_split",
    "test_indexer_cp_padded_gather_triton",
    "test_prefill_common_metadata_cuda",
    "test_pack_slots_to_paged",
]

# Mock only non-target transport/kernel boundaries; these verify scheduling,
# lifetime, and metadata contracts without loading a full DSv4 checkpoint.
_CONTRACT_TESTS = [
    "test_cp_pool_reader_owned_lens",
    "test_attention_cp_prefill_paths",
    "test_attention_csa_overlap",
    "test_attention_hca_overlap",
    "test_cache_lifecycle",
    "test_output_projection_all_reduce",
    "test_decode_topk_length",
    "test_indexer_forward_with_pending_nested",
    "test_mega_support",
    "test_prefill_mixed_layer_cache_store",
    "test_fp8_sparse_attn_decode_op",
    "test_sparse_decode_backend",
    "test_compressor_cp_merged_gather",
]

_INDIVIDUAL_TESTS = [
    "test_dsv4_persistent_topk",
    "test_flash_mla_decode_kernel_layout",
    "test_fused_compressor_meta_triton",
    "test_fused_decode_meta_comprehensive",
    "test_indexer_cp_padded_gather_triton",
    "test_indexer_fp8_score",
    "test_no_recompile",
    "test_prefill_common_metadata_cuda",
    "test_swa_cp_packed_gather_triton",
    "test_swa_dequant_large_stride",
    "test_swa_fp8_kv_roundtrip",
    "test_topk_v3",
]
_GROUP_TESTS = [name for name in _GPU_TESTS + _CONTRACT_TESTS if name not in _INDIVIDUAL_TESTS]
_GROUP_NAMES = ["dsv4_fp8_group_" + str(index) for index in range((len(_GROUP_TESTS) + 6) // 7)]

[
    dsv4_py_test(
        name = name,
        # Do not let the local integer-arithmetic assertion hide a skipped
        # large-stride CUDA regression when the worker lacks memory.
        args = [
            "-k",
            "SwaDequantLargeStrideTest",
        ] if name == "test_swa_dequant_large_stride" else (
            ["-k", "not(test_workspace_cross_device_rejected)"]
            if name == "test_dsv4_persistent_topk"
            else []
        ),
        gpu_count = 2 if name == "test_topk_v3" else 1,
        tags = ["multi_device"] if name == "test_topk_v3" else [],
        deps = _DSV4_FP8_TEST_DEPS,
    )
    for name in _INDIVIDUAL_TESTS
]

[
    dsv4_py_test_group(
        name = group_name,
        sources = _GROUP_TESTS[index * 7:(index + 1) * 7],
        deps = _DSV4_FP8_TEST_DEPS,
    )
    for index, group_name in enumerate(_GROUP_NAMES)
]

dsv4_py_test(
    name = "test_indexer_cp_padded_gather_distributed",
    gpu_count = 2,
    tags = ["multi_device"],
    deps = _DSV4_FP8_TEST_DEPS,
)

# Neither target provides a runnable model oracle in a CI sandbox: one
# hardcodes an external official model.py, the other has an empty fixture.
[
    dsv4_py_test(
        name = name,
        tags = [
            "external_fixture",
            "manual",
        ],
        deps = _DSV4_FP8_TEST_DEPS,
    )
    for name in [
        "test_dsv4_kv_cache",
        "test_varlen_prefill_oracle",
    ]
]

# Compares locally constructed F.linear/cat expressions, not CompressorFP8.
dsv4_py_test(
    name = "test_compressor_gemm_merge",
    tags = [
        "legacy_fixture",
        "manual",
    ],
    deps = _DSV4_FP8_TEST_DEPS,
)

# Preserve the combined correctness/benchmark script for explicit measurements.
# The ordinary target above collects only its correctness test.
cuda13_sm100_py_test(
    name = "test_fused_decode_meta_perf",
    srcs = ["test_fused_decode_meta_comprehensive.py"],
    main = "test_fused_decode_meta_comprehensive.py",
    tags = [
        "manual",
        "perf",
    ],
    deps = _DSV4_FP8_TEST_DEPS,
)

# Explicit entrypoints retain the scripts' strict torch.topk speed comparisons
# separately from the ordinary correctness gate.
[
    cuda13_sm100_py_test(
        name = name + "_perf",
        srcs = [name + ".py"],
        gpu_count = gpu_count,
        legacy_create_init = 0,
        main = name + ".py",
        tags = [
            "manual",
            "perf",
        ] + (["multi_device"] if gpu_count == 2 else []),
        deps = _DSV4_FP8_TEST_DEPS,
    )
    for name, gpu_count in [
        ("test_topk_v3", 2),
        ("test_dsv4_persistent_topk", 1),
    ]
]

test_suite(
    name = "dsv4_fp8_cuda13_unit",
    tests = [":" + name for name in _INDIVIDUAL_TESTS + _GROUP_NAMES] + [
        ":test_indexer_cp_padded_gather_distributed",
        ":test_mega_csa_rtp_eager",
        ":test_mega_hca_rtp_eager",
        ":test_mega_csa_adapter",
        ":test_mega_hca_adapter",
        ":test_grouped_output_weights",
    ],
)

# Keep the historical focused selection for callers that request it explicitly;
# dsv4_fp8_cuda13_unit now covers the complete x86 CUDA13 suite.
test_suite(
    name = "dsv4_fp8_cuda13_cross_arch",
    tests = [
        ":test_flash_mla_decode_kernel_layout",
        ":test_fused_compressor_meta_triton",
        ":test_fused_decode_meta_comprehensive",
        ":test_indexer_cp_padded_gather_distributed",
        ":test_indexer_cp_padded_gather_triton",
        ":test_indexer_fp8_score",
        ":test_no_recompile",
        ":test_prefill_common_metadata_cuda",
        ":test_swa_cp_packed_gather_triton",
        ":test_swa_fp8_kv_roundtrip",
    ],
)

dsv4_sm100_py_test(
    name = "test_mega_csa_rtp_eager",
    extra_srcs = ["mega_attention_test_utils.py"],
    deps = _DSV4_FP8_TEST_DEPS + [
        "//rtp_llm:deep_gemm",
    ],
    timeout = "long",
    only_x86 = True,
)

dsv4_sm100_py_test(
    name = "test_mega_hca_rtp_eager",
    extra_srcs = ["mega_attention_test_utils.py"],
    deps = _DSV4_FP8_TEST_DEPS + [
        "//rtp_llm:deep_gemm",
    ],
    timeout = "long",
    only_x86 = True,
)

[
    dsv4_sm100_py_test(
        name = name,
        deps = _DSV4_FP8_TEST_DEPS,
        only_x86 = True,
    )
    for name in ["test_mega_csa_adapter", "test_mega_hca_adapter"]
]

# CPU-contract tests that import libcuda.so.1 via rtp_llm.ops.compute_ops:
# pin to a GPU worker pool now that unpinned cuda13 actions land on CPU
# workers, and set GPU_COUNT=0 so gpu_lock hides devices without locking a GPU.
_CUDA13_LIBCUDA_EXEC_PROPERTIES = select({
    "@//:using_cuda13_x86": {"gpu": "L20_CU13", "gpu_count": "1"},
    "@//:using_cuda13_arm": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
    "//conditions:default": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
})

[
    py_test(
        name = name,
        srcs = [name + ".py"],
        deps = _DSV4_FP8_TEST_DEPS,
        env = {"CUDA_VISIBLE_DEVICES": "", "GPU_COUNT": "0"},
        exec_properties = _CUDA13_LIBCUDA_EXEC_PROPERTIES,
        target_compatible_with = _CUDA13_ONLY,
    )
    for name in [
        "test_sm120_sparse_mla",
    ]
]

[
    py_test(
        name = name,
        srcs = [name + ".py"],
        deps = _DSV4_FP8_TEST_DEPS,
        env = {"CUDA_VISIBLE_DEVICES": "", "GPU_COUNT": "0"},
        exec_properties = _CUDA13_LIBCUDA_EXEC_PROPERTIES,
        target_compatible_with = _CUDA13_ONLY,
    )
    for name in [
        "test_backend_contracts",
        "test_grouped_output_weights",
    ]
]

dsv4_sm120_py_test(
    name = "test_indexer_fp8_score_sm120",
    src = "test_indexer_fp8_score.py",
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_fp8_paged_indexer_score_sm120",
    src = "test_fp8_paged_indexer_score.py",
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_fp8_mqa_prefill_indexer_score_sm120",
    src = "test_fp8_mqa_prefill_indexer_score.py",
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_indexer_fp8_prefill_chain_sm120",
    src = "test_indexer_fp8_prefill_chain.py",
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_swa_fp8_kv_roundtrip_sm120",
    src = "test_swa_fp8_kv_roundtrip.py",
    args = [
        "-k",
        "Sm120",
    ],
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_pack_slots_to_paged_sm120",
    src = "test_pack_slots_to_paged.py",
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_dsv4_persistent_topk_sm120",
    src = "test_dsv4_persistent_topk.py",
    args = [
        "-k",
        "not(test_workspace_cross_device_rejected)",
    ],
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_dsv4_persistent_topk_multi_gpu",
    src = "test_dsv4_persistent_topk.py",
    gpu_count = 2,
    args = [
        "-k",
        "test_workspace_cross_device_rejected",
    ],
    deps = _DSV4_FP8_TEST_DEPS,
)

dsv4_sm120_py_test(
    name = "test_sm120_indexer_multidevice",
    src = "test_sm120_indexer_hardware.py",
    gpu_count = 2,
    args = [
        "-k",
        "test_sm120_native_mqa_nondefault_device",
    ],
    deps = _DSV4_FP8_TEST_DEPS,
)

[
    dsv4_sm120_py_test(
        name = name,
        deps = _DSV4_FP8_TEST_DEPS,
    )
    for name in [
        "test_sm120_cp_compressor_projection",
        "test_sm120_sparse_mla_hardware",
        "test_sm120_indexer_hardware",
        "test_sm120_prefill_indices_producer_matrix",
    ]
]
