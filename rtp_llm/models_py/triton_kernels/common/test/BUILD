load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")
load("//rtp_llm/models_py/test:defs.bzl", "models_py_test")

py_test (
    name = "silu_mul_masked_test",
    srcs = ["silu_mul_masked_test.py"],
    deps = [
        "//rtp_llm:matplotlib",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {
        "GPU_COUNT": "1",
    },
    # Not sm90-bound: the only hard constraint is Triton's fp8e4nv storage type,
    # which needs compute capability >= 89. A10 (sm86) would hard-fail with
    # "type fp8e4nv not supported in this architecture", so this runs on L20
    # (sm89) instead of H20. The H20 latency benchmark in this file is not
    # collected as a unit test.
    tags = ["L20_CU13"],
    exec_properties = {
        "gpu": "L20_CU13",
        "gpu_count": "1",
    },
)

py_test(
    name = "silu_mul_masked_heuristic_test",
    srcs = ["silu_mul_masked_heuristic_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

py_test(
    name = "test_moe_gating",
    srcs = ["test_moe_gating.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    exec_properties = {
        "gpu": "L20_CU13",
        "gpu_count": "1",
    },
    tags = ["L20_CU13"],
)

py_test(
    name = "scatter_qkv_test",
    srcs = ["scatter_qkv_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    exec_properties = {
        "gpu": "L20_CU13",
        "gpu_count": "1",
    },
    tags = ["L20_CU13"],
)

py_test(
    name = "fp8_small_quant_test",
    srcs = ["fp8_small_quant_test.py"],
    deps = ["//rtp_llm:testlib"],
    env = {"GPU_COUNT": "1"},
    tags = ["RTX_5000_PRO_CU13"],
    exec_properties = {"gpu": "RTX_5000_PRO_CU13", "gpu_count": "1"},
)

py_library(
    testonly = True,
    name = "vocab_gather_test_support",
    srcs = ["vocab_gather_fixture.py"],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:testlib"],
)

models_py_test(
    name = "silu_fp8_quant_test",
    src = "silu_fp8_quant_test.py",
    gpu = "RTX_5000_PRO_CU13",
)

models_py_test(
    name = "vocab_byte_gather_test",
    src = "vocab_byte_gather_test.py",
    gpu = "RTX_5000_PRO_CU13",
    deps = [
        ":vocab_gather_test_support",
    ],
)

models_py_test(
    name = "zero_centered_compile_test",
    src = "zero_centered_compile_test.py",
    gpu = "RTX_5000_PRO_CU13",
)

models_py_test(
    name = "grouped_qk_norm_test",
    src = "grouped_qk_norm_test.py",
    gpu = "RTX_5000_PRO_CU13",
)

models_py_test(
    name = "vocab_lookup_test",
    src = "vocab_lookup_test.py",
    gpu = "RTX_5000_PRO_CU13",
)

py_test(
    name = "aiter_verify_attention_test",
    srcs = ["test_aiter_verify_attention.py"],
    main = "test_aiter_verify_attention.py",
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {"gpu": "MI308X-ROCM7", "gpu_count": "1"},
)

py_test(
    name = "dflash_attention_cuda_test",
    srcs = ["dflash_attention_test.py"],
    main = "dflash_attention_test.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "1"},
    # Route to the L20_CU13 pool like the sibling CUDA kernel tests in this
    # package; a bare "H20" tag matches no worker pool, so bazel keeps the
    # action in [Sched] forever and the ut-sm8x job times out.
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
)

py_test(
    name = "dflash_attention_rocm_test",
    srcs = ["dflash_attention_test.py"],
    main = "dflash_attention_test.py",
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {"gpu": "MI308X-ROCM7", "gpu_count": "1"},
)

py_test(
    name = "dflash_attention_contract_test",
    srcs = ["dflash_attention_test.py"],
    main = "dflash_attention_test.py",
    args = ["DFlashAttentionContractTest"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
)

cuda13_sm100_py_test(
    name = "fused_activation_index_test",
    srcs = ["fused_activation_index_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
)

py_test(
    name = "fp8_group128_gate_test",
    srcs = ["fp8_group128_gate_test.py"],
    deps = ["//rtp_llm:testlib"],
    env = {"GPU_COUNT": "1"},
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    tags = ["open_skip", "SM103_CU13"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
