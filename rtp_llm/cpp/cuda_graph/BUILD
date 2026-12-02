load("@arch_config//:arch_select.bzl", "torch_deps")

cc_library(
    name = "cuda_graph_base",
    hdrs = [
        "cuda_graph_base.h",
    ],
    deps = [
        "//rtp_llm/models_py/bindings:op_defs",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "combo_position_ids_validation",
    hdrs = ["combo_position_ids_validation.h"],
    deps = torch_deps(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "prepared_attention_inputs_guard",
    hdrs = ["prepared_attention_inputs_guard.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "generation_prefill_cuda_graph_replay_metadata",
    hdrs = ["generation_prefill_cuda_graph_replay_metadata.h"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "cuda_graph_srcs",
    srcs = [
        "cuda_graph_device_shims.cc",
        "cuda_graph_utils.cc",
        "cuda_graph_runner.cc",
        "cuda_graph_prefill.cc",
        "cuda_graph_decode.cc",
    ],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "cuda_graph_hdrs",
    srcs = [
        "cuda_graph_base.h",
        "combo_position_ids_validation.h",
        "generation_prefill_cuda_graph_replay_metadata.h",
        "cuda_graph_device_shims.h",
        "prepared_attention_inputs_guard.h",
        "cuda_graph_utils.h",
        "cuda_graph_runner.h",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_graph_hdrs_lib",
    hdrs = [
        "cuda_graph_base.h",
        "cuda_graph_device_shims.h",
        "cuda_graph_utils.h",
        "cuda_graph_runner.h",
    ],
    deps = [
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/utils:device_tensor_utils",
        "//rtp_llm/models_py/bindings:op_defs",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_graph_impl",
    hdrs = [
        "cuda_graph_base.h",
        "cuda_graph_device_shims.h",
        "cuda_graph_utils.h",
        "cuda_graph_runner.h",
    ],
    # CPU/TPU 构建只编 shims（含 cpu/tpu stub 分支）：runner/prefill/decode/utils
    # 持有 at::cuda::CUDAGraph 成员且引擎侧对它们的引用均在 USING_CUDA/USING_ROCM 守卫内。
    srcs = [
        "cuda_graph_device_shims.cc",
    ] + select({
        "//:using_cuda": [
            "cuda_graph_utils.cc",
            "cuda_graph_runner.cc",
            "cuda_graph_prefill.cc",
            "cuda_graph_decode.cc",
        ],
        "@//:using_rocm": [
            "cuda_graph_utils.cc",
            "cuda_graph_runner.cc",
            "cuda_graph_prefill.cc",
            "cuda_graph_decode.cc",
        ],
        "//conditions:default": [],
    }),
    deps = torch_deps() + [
        "//rtp_llm/cpp/metrics:metrics",
        ":cuda_graph_base",
        ":combo_position_ids_validation",
        ":prepared_attention_inputs_guard",
        ":generation_prefill_cuda_graph_replay_metadata",
        ":cuda_graph_hdrs_lib",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:device_tensor_utils",
        "//rtp_llm/cpp/utils:profiling_scope",
        "//rtp_llm/cpp/utils:torch_cuda_oom",
        "//rtp_llm/models_py/bindings:op_defs",
        "//rtp_llm/models_py/bindings/common/kernels:fuse_copy_util",
        "//rtp_llm/models_py/bindings/common:fuse_copy_op",
        "@havenask//aios/kmonitor:kmonitor_client_cpp",
    ] + select({
        "//:using_cuda": [
            "//rtp_llm/models_py/bindings/cuda:cuda",
            "//rtp_llm/models_py/bindings/cuda/kernels:cuda_graph_prepare",
        ],
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/cuda/kernels:cuda_graph_prepare",
            "@local_config_rocm//rocm:rocm_headers",
            "@local_config_rocm//rocm:rocm",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    alwayslink = 1,
)
