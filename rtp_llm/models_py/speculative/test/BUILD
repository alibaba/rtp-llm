# DSV4 python tests target the CUDA13/Blackwell stack (deep_gemm >= 2.6, dsv4
# kernels, pytest closure). They are skipped as incompatible on other platforms
# instead of failing on pools that can never satisfy those dependencies.
_DSV4_CUDA13_ONLY = select({
    "@//:using_cuda13_x86": [],
    "@//:using_cuda13_arm": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

py_test(
    name = "test_glm53_dspark_convolution",
    srcs = ["test_glm53_dspark_convolution.py"],
    deps = ["//rtp_llm/models_py:models", "//rtp_llm:torch"],
)

py_test(
    name = "test_glm53_dspark_runtime",
    srcs = ["test_glm53_dspark_runtime.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_glm53_dspark_gpu",
    srcs = ["test_glm53_dspark_gpu.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_dspark_proposer",
    srcs = ["test_dspark_proposer.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    target_compatible_with = _DSV4_CUDA13_ONLY,
    # Imports libcuda (the DSpark proposer kernel wrappers): pin to a GPU
    # test pool now that unpinned cuda13 actions default to the CPU worker
    # pool. The x86 branch takes the L20 pool; the ARM lane (which also
    # runs this target) keeps the SM100_ARM_CU13 default. Every branch
    # carries a real pool value — an empty-dict default is NOT a GPU
    # request and lands the test on a CPU worker.
    exec_properties = select({
        "@//:using_cuda13_x86": {"gpu": "L20_CU13", "gpu_count": "1"},
        "@//:using_cuda13_arm": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
        "//conditions:default": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
    }),
)

py_test(
    name = "test_qwen3_dspark",
    srcs = ["test_qwen3_dspark.py"],
    deps = [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_qwen3_dflash",
    srcs = ["test_qwen3_dflash.py"],
    deps = [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    # The module imports librtp_compute_ops (via rtp_llm.ops.compute_ops and
    # the DFlash triton wrappers), which fails at import time on the default
    # CPU worker pool; pin to the same GPU pool as test_qwen3_dspark so the
    # target's cases are reachable there instead of failing the whole target
    # (and the test gate) on CPU lanes.
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_qwen3_dflash_weights",
    srcs = ["test_qwen3_dflash_weights.py"],
    deps = [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

py_test(
    name = "test_qwen3_dspark_config",
    srcs = ["test_qwen3_dspark_config.py"],
    deps = [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

py_test(
    name = "test_qwen3_dspark_weights",
    srcs = ["test_qwen3_dspark_weights.py"],
    deps = [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

py_test(
    name = "test_boundary_prepare",
    srcs = ["test_boundary_prepare.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    target_compatible_with = _DSV4_CUDA13_ONLY,
    exec_properties = select({
        "@//:using_cuda13_x86": {"gpu": "L20_CU13", "gpu_count": "1"},
        "@//:using_cuda13_arm": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
        "//conditions:default": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
    }),
)

py_test(
    name = "test_boundary_compatibility",
    srcs = ["test_boundary_compatibility.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    target_compatible_with = _DSV4_CUDA13_ONLY,
    exec_properties = select({
        "@//:using_cuda13_x86": {"gpu": "L20_CU13", "gpu_count": "2"},
        "@//:using_cuda13_arm": {"gpu": "SM100_ARM_CU13", "gpu_count": "2"},
        "//conditions:default": {"gpu": "SM100_ARM_CU13", "gpu_count": "2"},
    }),
)

py_test(
    name = "glm53_fused_kernels_cuda_test",
    srcs = ["glm53_fused_kernels_cuda_test.py"],
    deps = [
        "//rtp_llm:async_model",
        "//rtp_llm:models",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
