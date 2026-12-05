_CUDA13_ONLY = select({
    "@//:using_cuda13_x86": [],
    "@//:using_cuda13_arm": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

py_test(
    name = "kimi_k3_moe_capacity_test",
    srcs = ["kimi_k3_moe_capacity_test.py"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
    target_compatible_with = _CUDA13_ONLY,
)

py_test(
    name = "kimi_k3_review_repro_test",
    srcs = ["kimi_k3_review_repro_test.py"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
    target_compatible_with = _CUDA13_ONLY,
)

py_test(
    name = "dsv4_kv_cache_test",
    srcs = ["dsv4_kv_cache_test.py"],
    data = ["//:th_transformer_config"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "deepseek_v4_dspark_commit_only_test",
    srcs = ["deepseek_v4_dspark_commit_only_test.py"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "moe_config_propagation_test",
    srcs = ["moe_config_propagation_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "moe_cuda13_config_propagation_test",
    srcs = ["moe_cuda13_config_propagation_test.py"],
    deps = ["//rtp_llm:testlib"],
    target_compatible_with = _CUDA13_ONLY,
    # Initializes CUDA at import: pin to a GPU test pool now that unpinned
    # cuda13 actions default to the CPU worker pool. Every branch carries a
    # real pool value — an empty-dict default is NOT a GPU request and lands
    # the test on a CPU worker (see 3rdparty/trt_beam_search/tests/BUILD).
    exec_properties = select({
        "@//:using_cuda13_x86": {"gpu": "L20_CU13", "gpu_count": "1"},
        "@//:using_cuda13_arm": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
        "//conditions:default": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
    }),
)

py_test(
    name = "glm5_kv_cache_test",
    srcs = ["glm5_kv_cache_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "dsv41_kv_cache_test",
    srcs = ["dsv41_kv_cache_test.py"],
    data = ["//:th_transformer_config"],
    deps = ["//rtp_llm:testlib"],
    target_compatible_with = _CUDA13_ONLY,
    exec_properties = select({
        "@//:using_cuda13_x86": {"gpu": "L20_CU13", "gpu_count": "1"},
        "@//:using_cuda13_arm": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
        "//conditions:default": {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
    }),
)

py_test(
    name = "resident_weights_wiring_test",
    srcs = ["resident_weights_wiring_test.py"],
    deps = ["//rtp_llm:testlib"],
    env = {"GPU_COUNT": "0"},
)

py_test(
    name = "vision_bert_test",
    srcs = ["vision_bert_test.py"],
    deps = ["//rtp_llm:testlib"],
)
