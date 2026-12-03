# only can run in cu129 so mark as manual
py_test(
    name = "sparse_mla_stable_decode_test",
    srcs = ["sparse_mla_stable_decode_test.py", "sparse_mla_decode_op_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    tags = ["H20_CU13", "manual"],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "sparse_mla_op_test",
    srcs = ["sparse_mla_op_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    tags = [
        "H20_CU13",
        "manual",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "sparse_mla_fp8_decode_op_test",
    srcs = ["sparse_mla_decode_op_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    tags = [
        "H20_CU13",
        "manual",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "loop_swa_mla_test",
    srcs = ["loop_swa_mla_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    tags = ["SM103_CU13", "manual"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "loop_mla_fp8_scale_test",
    srcs = ["loop_mla_fp8_scale_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    tags = ["SM103_CU13", "manual"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "loop_swa_mla_cp_test",
    srcs = ["loop_swa_mla_cp_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
)

py_test(
    name = "loop_swa_mla_cp_sm103_test",
    timeout = "long",
    main = "loop_swa_mla_cp_test.py",
    srcs = ["loop_swa_mla_cp_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    args = ["-v"],
    env = {"GPU_COUNT": "8"},
    tags = ["SM103_CU13", "manual"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "8"},
)

py_test(
    name = "flashmla_sparse_cp_op_test",
    srcs = ["flashmla_sparse_cp_op_test.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    tags = [
        "H20_CU13",
        "manual",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "layered_prefill_cache_test",
    srcs = ["layered_prefill_cache_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    tags = ["H20_CU13", "manual"],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "pinned_mla_cache_test",
    srcs = ["pinned_mla_cache_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    tags = ["SM103_CU13", "manual"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
)

py_test(
    name = "glm5_cp_kv_prefetch_test",
    main = "cp_kv_prefetch_test.py",
    srcs = ["cp_kv_prefetch_test.py"],
    deps = ["//rtp_llm/models_py/standalone:py_standalone_testlib"],
    env = {"GPU_COUNT": "2"},
    tags = ["SM103_CU13", "manual"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "2"},
)

py_test(
    name = "glm_mrope_test",
    srcs = ["glm_mrope_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:modules"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)
