load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")

py_test_deps = [
    "//rtp_llm/models_py/standalone:py_standalone_testlib",
]

cuda13_sm100_py_test(
    name = "glm5_fused_quant_test",
    srcs = ["glm5_fused_quant_test.py"],
    deps = py_test_deps,
)

cuda13_sm100_py_test(
    name = "glm5_indexer_fusion_test",
    srcs = ["glm5_indexer_fusion_test.py"],
    deps = py_test_deps,
)

py_test (
    name = "norm_test",
    srcs = ["norm_test.py"],
    deps = py_test_deps,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test (
    name = "rmsresnorm_test",
    srcs = ["rmsresnorm_test.py"],
    deps = py_test_deps,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test (
    name = "fusedqkrmsnorm_test",
    srcs = ["fusedqkrmsnorm_test.py"],
    deps = py_test_deps,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test (
    name = "layernorm_test",
    srcs = ["layernorm_test.py"],
    deps = py_test_deps,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test (
    name = "fused_add_layernorm_test",
    srcs = ["fused_add_layernorm_test.py"],
    deps = py_test_deps,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test (
    name = "select_topk_op_test",
    srcs = ["select_topk_op_test.py"],
    deps = py_test_deps,
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "group_topk_test",
    srcs = ["group_topk_test.py"],
    deps = py_test_deps,
    tags = [
        "L20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "router_sigmoid_bias_test",
    srcs = ["router_sigmoid_bias_test.py"],
    deps = py_test_deps,
    # The fused GroupTopK input path is off by default (single-switch A/B).
    env = {"RTP_LLM_M3PRO_ROUTER_SIGMOID_BIAS_FUSION": "1"},
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test (
    name = "torch_symm_mem_test",
    srcs = ["torch_symm_mem_test.py"],
    deps = py_test_deps + [
        "//rtp_llm/models_py/distributed:collective_torch",
        "//rtp_llm/test/utils:test_util",
    ],
    env = {
        "TP_SIZE": "4",
        "WORLD_SIZE": "4",
    },
    # Must stay on H20: symm_mem.py:81 hard-gates on device_capability < 9, so on
    # sm86 every rank disables the communicator (24 skip hits, zero coverage) and
    # the SkipTest raised inside mp.spawn surfaces as an error rather than a skip.
    tags = [
        "H20_CU13",
        "open_skip",
    ],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test (
    name = "get_topk_ragged_cp_test",
    srcs = ["get_topk_ragged_cp_test.py"],
    deps = py_test_deps,
    env = {"GPU_COUNT": "2"},
    tags = ["H20_CU13"],
    exec_properties = {
        "gpu": "H20_CU13",
        "gpu_count": "2",
    },
)

py_test (
    name = "indexer_op_test",
    srcs = ["indexer_op_test.py"],
    deps = py_test_deps,
    tags = ["H20_CU13"],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "indexer_fused_rope_quant_test",
    srcs = ["indexer_fused_rope_quant_test.py"],
    deps = py_test_deps,
    tags = ["H20_CU13"],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "activation_test",
    srcs = ["activation_test.py"],
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
    deps = py_test_deps,
)
