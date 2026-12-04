py_test(
    name = "test_glm53_dspark_convolution",
    srcs = ["test_glm53_dspark_convolution.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "test_glm53_dspark_runtime",
    srcs = ["test_glm53_dspark_runtime.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "test_glm53_dspark_gpu",
    srcs = ["test_glm53_dspark_gpu.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "glm53_fused_kernels_cuda_test",
    srcs = ["glm53_fused_kernels_cuda_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "test_glm53_dspark_attention",
    srcs = ["test_glm53_dspark_attention.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
    env = {"GPU_COUNT": "0"},
)
