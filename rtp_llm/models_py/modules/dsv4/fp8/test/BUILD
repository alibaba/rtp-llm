load("//rtp_llm/models_py/modules/dsv4/test:defs.bzl", "dsv4_py_test", "dsv4_py_test_group", "dsv4_sm100_py_test")
load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

package(default_visibility = ["//visibility:public"])

_DSV4_FP8_TEST_DEPS = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
    "//rtp_llm:testlib",
]

py_library(
    name = "fp8_test_utils",
    srcs = ["fp8_test_utils.py"],
    deps = _DSV4_FP8_TEST_DEPS,
)

py_library(
    name = "mega_attention_test_utils",
    srcs = ["mega_attention_test_utils.py"],
    deps = _DSV4_FP8_TEST_DEPS + [":fp8_test_utils"],
)

_DSV4_FP8_DEPS = _DSV4_FP8_TEST_DEPS + [
    ":fp8_test_utils",
]

_DSV4_FP8_MEGA_DEPS = _DSV4_FP8_DEPS + [
    ":mega_attention_test_utils",
    "//rtp_llm:deep_gemm",
]

# Numerical kernels and the associated metadata/pool boundary regressions.
_GPU_TESTS = [
    "test_compressor_fp8_per_token",
    "test_compressor_prepare_metadata_varlen",
    "test_compressor_raw_dispatch",
    "test_decode_swa_write",
    "test_dsv4_persistent_topk",
    "test_topk_v3",
    "test_dsv4_top_k_per_row_prefill",
    "test_fused_compressor_meta_triton",
    "test_dspark_meta_triton",
    "test_ring_write_mask",
    "test_fp8_mqa_prefill_indexer_score",
    "test_fused_qnorm_quant",
    "test_indexer_fp8_prefill_chain",
    "test_indexer_fp8_prefill_meta",
    "test_indexer_fp8_quant_triton",
    "test_indexer_fp8_score",
    "test_indexer_q_fp8_quant",
    "test_swa_combine_topk",
    "test_swa_cp_packed_gather_triton",
    "test_swa_dequant_large_stride",
    "test_swa_fp8_kv_roundtrip",
    "test_swa_prefill_varlen",
    "test_workspace_prefill_varlen",
    "test_no_recompile",
    "test_decode_attn_metadata_start_pos",
    "test_flash_mla_decode_kernel_layout",
    "test_fused_decode_meta_comprehensive",
    "test_compressor_start_finish_prefill",
    "test_prefill_sync_and_kernel_parity",
    "test_indexer_cp_padded_gather_triton",
    "test_prefill_common_metadata_cuda",
    "test_prefill_mixed_cache_reuse",
]

# Mock only non-target transport/kernel boundaries; these verify scheduling,
# lifetime, and metadata contracts without loading a full DSv4 checkpoint.
_CONTRACT_TESTS = [
    "test_attention_cp_prefill_paths",
    "test_decode_topk_length",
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
        ] if name == "test_swa_dequant_large_stride" else [],
        gpu_count = 2 if name == "test_topk_v3" else 1,
        tags = ["multi_device"] if name == "test_topk_v3" else [],
        deps = _DSV4_FP8_DEPS,
    )
    for name in _INDIVIDUAL_TESTS
]

[
    dsv4_py_test_group(
        name = group_name,
        sources = _GROUP_TESTS[index * 7:(index + 1) * 7],
        deps = _DSV4_FP8_DEPS,
    )
    for index, group_name in enumerate(_GROUP_NAMES)
]

dsv4_py_test(
    name = "test_indexer_cp_padded_gather_distributed",
    gpu_count = 2,
    tags = ["multi_device"],
    deps = _DSV4_FP8_DEPS,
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
    deps = _DSV4_FP8_DEPS,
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
        deps = _DSV4_FP8_DEPS,
    )
    for name, gpu_count in [
        ("test_topk_v3", 2),
        ("test_dsv4_persistent_topk", 1),
    ]
]

dsv4_py_test(
    name = "test_cp_pool_swa_parity",
    src = "test_cp_pool_swa_parity.py",
    args = [
        "-k",
        "test_parity_cp_pool_swa_ops",
    ],
    deps = _DSV4_FP8_DEPS,
)

test_suite(
    name = "dsv4_fp8_cuda13_unit",
    tests = [":" + name for name in _INDIVIDUAL_TESTS + _GROUP_NAMES] + [
        ":test_indexer_cp_padded_gather_distributed",
        ":test_mega_csa_rtp_eager",
        ":test_mega_hca_rtp_eager",
        ":test_mega_csa_adapter",
        ":test_mega_hca_adapter",
        ":test_cp_pool_swa_parity",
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

[
    dsv4_sm100_py_test(
        name = name,
        deps = _DSV4_FP8_MEGA_DEPS,
        timeout = "long",
        only_x86 = True,
    )
    for name in ["test_mega_csa_rtp_eager", "test_mega_hca_rtp_eager"]
]

[
    dsv4_sm100_py_test(
        name = name,
        deps = _DSV4_FP8_DEPS + [":mega_attention_test_utils"],
        only_x86 = True,
    )
    for name in ["test_mega_csa_adapter", "test_mega_hca_adapter"]
]

dsv4_sm100_py_test(
    name = "test_decode_graph_memset_audit",
    args = ["-s"],
    deps = _DSV4_FP8_MEGA_DEPS + [
        "//rtp_llm/models_py/modules/dsv4/test:dsv4_test_utils",
    ],
    timeout = "long",
    only_x86 = True,
)
