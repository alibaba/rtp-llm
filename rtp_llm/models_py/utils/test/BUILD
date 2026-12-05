load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

py_test(
    name = "cutlass_import_path_test",
    srcs = ["cutlass_import_path_test.py"],
    deps = ["//rtp_llm/models_py:utils"],
)

py_test (
    name = "arch_test",
    srcs = ["arch_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
)

py_test (
    name = "deepgemm_test",
    srcs = ["deepgemm_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    # Must stay on H20: the prebuilt deep_gemm_cpp .so only instantiates
    # SM90ArchSpec/SM100ArchSpec, so sm86 hits "Unsupported architecture".
    tags = ["H20_CU13"],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "1",
    },
)

py_test (
    name = "debug_test",
    srcs = ["debug_test.py"],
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

py_test (
    name = "typed_storage_view_test",
    srcs = ["typed_storage_view_test.py"],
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

cuda13_sm100_py_test(
    name = "stream_dag_cuda_graph_test",
    srcs = ["stream_dag_cuda_graph_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm:triton",
    ],
)
