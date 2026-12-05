load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

cuda13_sm100_py_test(
    name = "attention_residual_native_test",
    srcs = ["attention_residual_native_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)

cuda13_sm100_py_test(
    name = "test_attn_res_perf",
    srcs = ["test_attn_res_perf.py"],
    only_x86 = True,
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
)
