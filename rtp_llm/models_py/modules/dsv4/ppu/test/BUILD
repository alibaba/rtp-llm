load("@arch_config//:arch_select.bzl", "triton_deps")

_PPU_COMPAT = select({
    "@//:using_ppu": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

_PPU_DEFAULT_DEPS = ["//rtp_llm/models_py:models", "//rtp_llm:testlib"]

_PPU_NUMERICAL_TESTS = [
    ("fused_permute_test", "test_fused_permute.py", ["//rtp_llm:torch"]),
    (
        "flash_mla_runtime_test",
        "test_flash_mla_runtime.py",
        ["//rtp_llm/models_py:models", "//rtp_llm/models_py:flash-mla", "//rtp_llm:torch"],
    ),
    ("decode_hc_test", "test_decode_hc.py", _PPU_DEFAULT_DEPS),
    ("fp4_indexer_chunk_state_test", "test_fp4_indexer_chunk_state.py", _PPU_DEFAULT_DEPS),
    ("bf16_radix_topk_test", "test_bf16_radix_topk.py", _PPU_DEFAULT_DEPS),
    ("mtp_queries_test", "test_ppu_mtp_queries.py", _PPU_DEFAULT_DEPS),
    ("decode_hc_norm_test", "test_decode_hc_norm.py", _PPU_DEFAULT_DEPS),
    ("decode_moe_output_test", "test_decode_moe_output.py", _PPU_DEFAULT_DEPS),
    ("topk_padding_test", "test_topk_padding.py", _PPU_DEFAULT_DEPS),
    ("prefill_optimizations_test", "test_prefill_optimizations.py", _PPU_DEFAULT_DEPS),
]

py_library(
    name = "ppu_test_runtime",
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:config", "//rtp_llm:testlib", "//rtp_llm/models_py:models"] + select({
        "@//:using_ppu": ["//rtp_llm/models_py:deep_gemm", "//rtp_llm/models_py:deep_ep", "//rtp_llm:tilelang", "@pip_ppu_torch//deep_gemm_mega"],
        "//conditions:default": [],
    }) + triton_deps(["triton"]),
)

py_test(
    name = "decode_fusions_test",
    srcs = ["test_decode_fusions.py"],
    main = "test_decode_fusions.py",
    data = ["//rtp_llm/models_py:ppu_sources"],
    deps = ["//rtp_llm/models_py:models", "//rtp_llm:testlib"] + select({"@//:using_ppu": [":ppu_test_runtime"], "//conditions:default": []}),
    tags = ["manual", "ppu"],
    target_compatible_with = _PPU_COMPAT,
)

py_test(
    name = "fp4_indexer_request_slices_test",
    srcs = ["test_fp4_indexer_request_slices.py"],
    main = "test_fp4_indexer_request_slices.py",
    data = ["//rtp_llm/models_py:ppu_sources"],
    deps = ["//rtp_llm/models_py:models", "//rtp_llm:testlib"] + select({"@//:using_ppu": [":ppu_test_runtime"], "//conditions:default": []}),
    exec_properties = {"gpu": "PPU-ZW810E"},
    tags = ["PPU-ZW810E"],
    target_compatible_with = _PPU_COMPAT,
)

py_test(
    name = "ppu_init_and_metadata_contract_test",
    srcs = ["test_ppu_init_and_metadata_contract.py"],
    main = "test_ppu_init_and_metadata_contract.py",
    env = {"GPU_COUNT": "1"},
    data = ["//rtp_llm/models_py:ppu_sources"],
    deps = ["//rtp_llm/models_py:models", "//rtp_llm:testlib"],
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

[
    py_test(
        name = name,
        srcs = [src, "ppu_test_main.py"],
        main = "ppu_test_main.py",
        args = ["--devices", "1", "$(location " + src + ")"],
        env = {"GPU_COUNT": "1"},
        exec_properties = {"gpu": "PPU-ZW810E", "gpu_count": "1"},
        data = ["//rtp_llm/models_py:ppu_sources"],
        deps = [":ppu_test_runtime", "//rtp_llm:device"] + extra_deps,
        tags = ["PPU-ZW810E"],
        target_compatible_with = _PPU_COMPAT,
    )
    for name, src, extra_deps in _PPU_NUMERICAL_TESTS
]

test_suite(
    visibility = ["//visibility:public"],
    name = "ppu_source_regression_tests",
    tests = [
        ":fp4_indexer_request_slices_test",
    ],
)

test_suite(
    visibility = ["//visibility:public"],
    name = "dsv4_ppu_runtime_contracts",
    tests = [
        "//rtp_llm/cpp/normal_engine/speculative/test:mtp_executor_test",
        ":fp4_indexer_request_slices_test",
    ],
)

test_suite(
    visibility = ["//visibility:public"],
    name = "dsv4_ppu_m890p_manual_tests",
    tags = ["manual"],
    tests = [
        ":decode_fusions_test",
    ],
)

test_suite(
    visibility = ["//visibility:public"],
    name = "dsv4_ppu_numerical_tests",
    tests = [":" + name for name, _, _ in _PPU_NUMERICAL_TESTS],
)
