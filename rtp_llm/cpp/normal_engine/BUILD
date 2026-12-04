load("//:def.bzl", "copts")
load("//bazel:arch_select.bzl", "torch_deps")

cc_library(
    name = "normal_engine",
    hdrs = glob([
        "*.h",
        "speculative/*.h",
    ]),
    srcs = glob([
        "*.cc",
        "speculative/*.cc",
    ]),
    deps = [
        "//rtp_llm/cpp/utils:mtp_fusion",
        "//rtp_llm/cpp/observability:execution_recorder",
        "//rtp_llm/cpp/config:role_types",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/models/prefill_progress",
        "//rtp_llm/cpp/engine_base:engine_base",
        "//rtp_llm/cpp/engine_base/stream:generate_config",
        "//rtp_llm/cpp/engine_base:worker_status_info",
        "//rtp_llm/cpp/engine_base:profiler",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/engine_base/system_prompt:system_prompt",
        "//rtp_llm/cpp/engine_base/system_prompt:system_prompt_constructor",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/models:eplb",
        "//rtp_llm/cpp/cuda_graph:cuda_graph_base",
        "//rtp_llm/cpp/distribute:rpc_cpu_tp_broadcaster_hdr",
        "//rtp_llm/cpp/utils:tensor_debug_utils",
        "//rtp_llm/cpp/utils:coordinated_stop_util",
        "//rtp_llm/cpp/utils:profiling_scope",
        "//rtp_llm/models_py/bindings:op_defs",
    ] + select({
        "//:using_cuda": [
            "//rtp_llm/models_py/bindings/cuda/ops:standalone_ops",
            "//rtp_llm/models_py/bindings/cuda/kernels:mtp_target_verify_prepare",
            "//rtp_llm/models_py/bindings/cuda/kernels:dspark_confidence",
            "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_fp32",
            "//rtp_llm/models_py/bindings/cuda/kernels:mtp_token_gather",
            "//rtp_llm/models_py/bindings/cuda/kernels:kernels_speculative_sampling",
            "//rtp_llm/models_py/bindings/cuda/kernels:cuda_graph_prepare",
            "//rtp_llm/cpp/cuda_graph:cuda_graph_impl",
        ],
        "@//:using_rocm": [
            "//rtp_llm/cpp/cuda_graph:cuda_graph_impl",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "dspark_policy_headers",
    hdrs = ["speculative/DSparkAdaptiveBudget.h", "speculative/DSparkSampleSeed.h"],
    visibility = ["//visibility:public"],
)
