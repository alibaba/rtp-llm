load("//rtp_llm/models_py/modules/dsv4/test:defs.bzl", "dsv4_py_test", "dsv4_sm100_py_test", "dsv4_sm120_py_test")

_CUDA13_ONLY = select({
    "@//:using_cuda13_x86": [],
    "@//:using_cuda13_arm": [],
    "//conditions:default": ["@platforms//:incompatible"],
})

dsv4_sm120_py_test(
    name = "test_sm120_decode_combine",
    args = [
        "--deselect=rtp_llm/models_py/modules/factory/fused_moe/utils/test/test_sm120_decode_combine.py::test_bounded_dispatch_with_real_nccl_2rank",
        "--deselect=rtp_llm/models_py/modules/factory/fused_moe/utils/test/test_sm120_decode_combine.py::test_bounded_dispatch_with_real_nccl_4rank",
        "--deselect=rtp_llm/models_py/modules/factory/fused_moe/utils/test/test_sm120_decode_combine.py::test_fixed_graph_dispatch_with_real_nccl_4rank",
    ],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
    visibility = ["//visibility:public"],
)

dsv4_sm120_py_test(
    name = "test_sm120_prefill_stage_transport_4rank",
    src = "test_sm120_prefill_stage_transport.py",
    gpu_count = 4,
    args = ["-k", "test_two_cp2_ep2_stages_run_independent_moe_rounds"],
    timeout = "moderate",
    deps = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"],
    visibility = ["//visibility:public"],
)

dsv4_sm120_py_test(
    name = "test_sm120_prefill_stage_transport_8rank",
    src = "test_sm120_prefill_stage_transport.py",
    gpu_count = 8,
    args = ["-k", "test_two_cp4_ep4_stages_run_independent_moe_rounds"],
    timeout = "moderate",
    # Eight-GPU tests starve the shared SM120 PR lane; 4-rank covers the transport contract.
    tags = ["manual"],
    deps = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"],
    visibility = ["//visibility:public"],
)

dsv4_sm120_py_test(
    name = "test_sm120_decode_workspace",
    timeout = "long",
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
)

dsv4_sm120_py_test(
    name = "test_sm120_moe_numerics",
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm/resident_weights",
        "//rtp_llm:testlib",
    ],
)

dsv4_sm120_py_test(
    name = "test_sm120_decode_transport",
    src = "test_sm120_decode_combine.py",
    gpu_count = 2,
    args = ["-k", "test_bounded_dispatch_with_real_nccl_2rank"],
    deps = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"],
)

dsv4_sm120_py_test(
    name = "test_sm120_decode_transport_4rank",
    src = "test_sm120_decode_combine.py",
    gpu_count = 4,
    args = ["-k", "test_bounded_dispatch_with_real_nccl_4rank"],
    # Required DP4/EP4 decode baseline.
    deps = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"],
)

dsv4_sm120_py_test(
    name = "test_sm120_decode_graph_transport_4rank",
    src = "test_sm120_decode_combine.py",
    timeout = "long",
    gpu_count = 4,
    args = ["-k", "test_fixed_graph_dispatch_with_real_nccl_4rank"],
    deps = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"],
)

py_test(
    name = "timeline_test",
    srcs = ["timeline_test.py"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "quantized_linear_import_test",
    srcs = ["quantized_linear_import_test.py"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "shared_expert_test",
    srcs = ["shared_expert_test.py"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "fp8_fp4_layer_test",
    srcs = ["fp8_fp4_layer_test.py"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "test_moe_weight_adapter",
    srcs = ["test_moe_weight_adapter.py"],
    deps = ["//rtp_llm/models_py:modules", "//rtp_llm:testlib"],
    target_compatible_with = _CUDA13_ONLY,
)

py_test(
    name = "test_mega_moe_jit_warmup",
    srcs = ["test_mega_moe_jit_warmup.py"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
    target_compatible_with = _CUDA13_ONLY,
)

py_test(
    name = "mega_moe_static_buf_test",
    srcs = ["mega_moe_static_buf_test.py"],
    deps = ["//rtp_llm:testlib"],
    target_compatible_with = _CUDA13_ONLY,
)

dsv4_py_test(
    name = "test_chunked_moe",
    deps = [
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
    visibility = ["//visibility:public"],
)

dsv4_sm100_py_test(
    name = "test_shared_expert_executor",
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
    visibility = ["//visibility:public"],
    only_x86 = True,
)

dsv4_sm120_py_test(
    name = "test_shared_expert_executor_sm120",
    src = "test_shared_expert_executor.py",
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
    visibility = ["//visibility:public"],
)

dsv4_sm100_py_test(
    name = "test_mega_moe_input_packer",
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
    visibility = ["//visibility:public"],
    only_x86 = True,
)
