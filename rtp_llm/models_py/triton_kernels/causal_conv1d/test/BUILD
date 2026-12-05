load("@arch_config//:arch_select.bzl", "requirement")
load("@pip_gpu_cuda13_torch//:requirements.bzl", cuda13_x86_requirement = "requirement")

requirement([
    "triton",
    "torch",
    "numpy",
])

py_test(
    name = "test_casual_conv1d_prefill",
    srcs = [
        "test_casual_conv1d_prefill.py",
    ],
    deps = [
        "//rtp_llm/models_py/triton_kernels:causal_conv1d",
        "//rtp_llm/test/utils:test_util",
    ] + [
        ":numpy",
        ":torch",
        ":triton",
    ],
    visibility = ["//visibility:public"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_casual_conv1d_decode",
    srcs = [
        "test_casual_conv1d_decode.py",
    ],
    deps = [
        "//rtp_llm/models_py/triton_kernels:causal_conv1d",
        "//rtp_llm/test/utils:test_util",
    ] + [
        ":numpy",
        ":torch",
        ":triton",
    ],
    visibility = ["//visibility:public"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "test_paged_short_conv_prefill_perf",
    srcs = [
        "test_paged_short_conv_prefill_perf.py",
    ],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm/models_py/triton_kernels:causal_conv1d",
        "//rtp_llm/test/utils:test_util",
    ] + [
        ":numpy",
        ":torch",
        ":triton",
    ] + select({
        "@//:using_cuda13_x86": [cuda13_x86_requirement("flash-linear-attention")],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    tags = ["SM103_CU13"],
)
