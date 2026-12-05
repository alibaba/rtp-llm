py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

py_test(
    name = "nvfp4_dispatch_test",
    srcs = ["nvfp4_dispatch_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
    env = {"GPU_COUNT": "1", "OMP_NUM_THREADS": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    timeout = "eternal",
)

py_test(
    name = "nvfp4_dispatch_collective_test",
    srcs = ["nvfp4_dispatch_test.py"],
    main = "nvfp4_dispatch_test.py",
    args = ["--distributed"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
    env = {"GPU_COUNT": "2", "OMP_NUM_THREADS": "1"},
    tags = ["SM103_CU13", "multi_device"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "2"},
    timeout = "eternal",
)

py_test(
    name = "collective_projection_gemm_rs_test",
    srcs = ["collective_projection_gemm_rs_test.py"],
    data = ["//rtp_llm/models_py:collective_projection_gemm_rs_test_sources"],
    deps = ["//rtp_llm:torch"],
    env = {"GPU_COUNT": "0"},
    timeout = "short",
)

py_test(
    name = "bf16_collective_projection_test",
    srcs = ["bf16_collective_projection_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
    env = {"GPU_COUNT": "2"},
    tags = ["SM103_CU13", "multi_device"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "2"},
)

py_test(
    name = "fp8_deepgemm_linear_out_test",
    srcs = ["fp8_deepgemm_linear_out_test.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    # Imports the real kernel chain (rtp_llm.ops.compute_ops ->
    # librtp_compute_ops), so it needs the full testlib and a GPU pool.
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "fp8_linear_test",
    srcs = [
        "fp8_linear_test.py",
        "fp8_linear_test_launcher.py",
    ],
    main = "fp8_linear_test_launcher.py",
    deps = py_test_deps,
    tags = ["H20_CU13"],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "fp8_deepgemm_linear_quantized_input_contract_test",
    srcs = ["fp8_deepgemm_linear_quantized_input_contract_test.py"],
    deps = py_test_deps,
)

py_test(
    name = "fp8_deepgemm_linear_sm100_arm_test",
    srcs = [
        "fp8_deepgemm_linear_sm100_arm_test.py",
        "fp8_deepgemm_linear_sm120_test.py",
        "fp8_linear_test.py",
    ],
    deps = py_test_deps,
    tags = ["SM100_ARM_CU13"],
    exec_properties = {"gpu": "SM100_ARM_CU13"},
)

py_test(
    name = "fp8_deepgemm_linear_sm120_test",
    srcs = [
        "fp8_deepgemm_linear_sm120_test.py",
        "fp8_linear_test.py",
    ],
    deps = py_test_deps,
    tags = ["RTX_5000_PRO_CU13"],
    exec_properties = {"gpu": "RTX_5000_PRO_CU13"},
)

py_test(
    name = "fp4_gemm_linear_test",
    srcs = ["fp4_gemm_linear_test.py"],
    deps = py_test_deps,
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "dynamic_nvfp4_linear_test",
    srcs = ["dynamic_nvfp4_linear_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "nvfp4_sm103_tactic_test",
    srcs = ["nvfp4_sm103_tactic_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
