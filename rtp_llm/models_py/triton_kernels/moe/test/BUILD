load("//rtp_llm/models_py/test:defs.bzl", "models_py_test")

load("//rtp_llm/test/utils:cuda13_sm100_test.bzl", "cuda13_sm100_py_test")
load("//rtp_llm/models_py/modules/dsv4/test:defs.bzl", "dsv4_sm100_py_test")
load("@arch_config//:arch_select.bzl", "requirement")

requirement([
    "triton",
    "torch",
    "numpy",
])

py_test(
    name = "test_k31_decode_topk",
    srcs = ["test_k31_decode_topk.py"],
    deps = [
        "//rtp_llm:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["SM103_CU13"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "test_remap_local_ids",
    srcs = ["test_remap_local_ids.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
    ] + [
        ":torch",
        ":triton",
    ],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {
        "gpu": "MI308X-ROCM7",
        "gpu_count": "1",
    },
)

py_test(
    name = "test_fixed_order_route_reduce",
    srcs = ["test_fixed_order_route_reduce.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
    ] + [":triton", ":torch"],
    env = {"GPU_COUNT": "1"},
    tags = ["rocm"],
    exec_properties = {'gpu': 'MI308X-ROCM7', 'gpu_count': '1'},
)

py_test(
    name = "test_ep_kernels",
    srcs = ["test_ep_kernels.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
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
    name = "test_ep_scatter",
    srcs = ["test_ep_scatter.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
    ] + [
        ":torch",
        ":triton",
    ],
    visibility = ["//visibility:public"],
    tags = ["H20_CU13"],
    # The crash source is gone: test_old_kernel_reads_poison is now opt-in behind
    # RTP_LLM_EP_SCATTER_POISON_DIAG. It asserted nothing and only printed a
    # mismatch count, yet drove a knowingly racy kernel 100 times, and when that
    # raised an illegal memory access the poisoned CUDA context took every sibling
    # test down with it -- which is what made this target order-dependent (2 of 3
    # sm86 runs failed, passing when run alone). test_new_kernel_immune_to_poison
    # is the real gate and still runs by default.
    #
    # Still pinned to H20, where it passes today, because the first test to fail on
    # sm86 was never isolated -- it could have been the 200-round stress case in
    # TestEpScatter1Correctness rather than the poison class. Candidate for A10 once
    # someone confirms a clean sm86 run with the diagnostic gated.
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "test_mega_moe_gate_pack",
    srcs = ["test_mega_moe_gate_pack.py"],
    deps = [
        "//rtp_llm/models_py/triton_kernels:moe",
    ] + [
        ":torch",
        ":triton",
    ],
    visibility = ["//visibility:public"],
    tags = ["H20_CU13"],
    exec_properties = {"gpu": "H20_CU13"},
)

cuda13_sm100_py_test(
    name = "test_gate_fused",
    srcs = ["test_gate_fused.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    only_x86 = True,
)

cuda13_sm100_py_test(
    name = "test_silu_mul_split",
    srcs = ["test_silu_mul_split.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    only_x86 = True,
)

cuda13_sm100_py_test(
    name = "test_silu_mul_fp8_quant",
    srcs = ["test_silu_mul_fp8_quant.py"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    only_x86 = True,
)

dsv4_sm100_py_test(
    name = "test_mega_moe_se_input_pack",
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    visibility = ["//visibility:public"],
    only_x86 = True,
)

dsv4_sm100_py_test(
    name = "test_mega_moe_gate_pack_cuda13",
    src = "test_mega_moe_gate_pack.py",
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:modules",
    ],
    visibility = ["//visibility:public"],
    only_x86 = True,
)

cuda13_sm100_py_test(
    name = "test_mega_moe_input_packer_perf",
    srcs = ["test_mega_moe_input_packer_perf.py"],
    deps = ["//rtp_llm/models_py/triton_kernels:moe"],
)

cuda13_sm100_py_test(
    name = "test_mega_moe_output_add_index_width",
    srcs = ["test_mega_moe_output_add_index_width.py"],
    deps = [
        ":torch",
        ":triton",
        "//rtp_llm/models_py/triton_kernels:moe",
    ],
)

models_py_test(
    name = "qwen4_topk_test",
    src = "qwen4_topk_test.py",
    gpu = "L20_CU13",
)

py_library(
    testonly = True,
    name = "small_moe_test_support",
    srcs = ["small_moe_fixture.py"],
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm:testlib"],
)

models_py_test(
    name = "decode_alignment_test",
    src = "decode_alignment_test.py",
    gpu = "RTX_5000_PRO_CU13",
)

models_py_test(
    name = "small_moe_gemv_test",
    src = "small_moe_gemv_test.py",
    gpu = "RTX_5000_PRO_CU13",
    deps = [
        ":small_moe_test_support",
    ],
)

cuda13_sm100_py_test(
    name = "test_k3_fused_router_pack",
    srcs = ["test_k3_fused_router_pack.py"],
    deps = [
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
        "//rtp_llm/models_py/triton_kernels:moe",
    ],
    only_x86 = True,
)

cuda13_sm100_py_test(
    name = "test_fused_sigmoid_topk_perf",
    srcs = ["test_fused_sigmoid_topk_perf.py"],
    deps = [
        "//rtp_llm:models",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/standalone:py_standalone_testlib",
    ],
    only_x86 = True,
)
