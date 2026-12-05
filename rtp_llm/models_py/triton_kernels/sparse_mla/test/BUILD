load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

cuda13_sm100_py_test(
    name = "test_dsa_head_weights_fp32",
    srcs = ["test_dsa_head_weights_fp32.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm/models_py/triton_kernels:sparse_mla",
    ],
    only_x86 = True,
)
