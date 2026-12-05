load("@arch_config//:arch_select.bzl", "requirement")

requirement([
    "torch",
    "triton",
])

py_test(
    name = "test_dsa_buffer_ops",
    srcs = ["test_dsa_buffer_ops.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:mla",
        ":torch",
        ":triton",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
