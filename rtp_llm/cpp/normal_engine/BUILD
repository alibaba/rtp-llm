load("//:def.bzl", "copts", "cuda_copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

cc_library(
    name = "mtp_device_prepare_kernels",
    srcs = ["speculative/MtpDevicePrepareKernels.cu"],
    hdrs = ["speculative/MtpDevicePrepareKernels.h"],
    deps = [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
        "//rtp_llm/models_py/bindings/cuda/kernels:cuda_graph_direct_prepare",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    copts = cuda_copts(),
    visibility = ["//visibility:public"],
)

# Header-only PP wire types so consumers can depend on them without the whole executor.
cc_library(
    name = "pipeline_types",
    hdrs = ["pipeline/PPTypes.h"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/engine_base/stream:generate_config",
        "//rtp_llm/cpp/engine_base/stream:generate_types",
        "//rtp_llm/cpp/utils:error_code",
        "//rtp_llm/models_py/bindings/core:op_data",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "dspark_adaptive_budget",
    hdrs = ["speculative/DSparkAdaptiveBudget.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "dspark_sample_seed",
    hdrs = ["speculative/DSparkSampleSeed.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "normal_engine",
    hdrs = glob(
        [
            "*.h",
            "speculative/*.h",
            "accuracy/*.h",
        ],
        exclude = [
            "speculative/MtpDevicePrepareKernels.h",
        ],
    ) + [
        "pipeline/PPBatchStreamProcessor.h",
        "pipeline/PPExecutor.h",
        "pipeline/PPSerialization.h",
        "pipeline/PPTransport.h",
    ],
    srcs = glob(
        [
            "*.cc",
            "speculative/*.cc",
        ],
    ) + [
        "pipeline/PPBatchStreamProcessor.cc",
        "pipeline/PPExecutor.cc",
        "pipeline/PPSerialization.cc",
        "pipeline/PPTransport.cc",
    ] + select({
        "//:using_cuda": glob(["accuracy/*.cc"]),
        "//conditions:default": [],
    }),
    deps = [
        "//rtp_llm/cpp/distribute:cpu_tp_broadcaster",
        ":pipeline_types",
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:pp_topology_validator",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/config:rank_layout",
        "//rtp_llm/cpp/config:stage_layer_range",
        "//rtp_llm/cpp/config:role_types",
        "//rtp_llm/cpp/cuda_graph:cuda_graph_hdrs_lib",
        "//rtp_llm/cpp/engine_base:executor",
        "//rtp_llm/cpp/metrics",
        "//rtp_llm/cpp/model_utils:model_utils",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/observability:execution_recorder",
        "//rtp_llm/cpp/engine_base:engine_base",
        "//rtp_llm/cpp/utils:device_pin",
        "//rtp_llm/cpp/utils:serving_device_health",
        "//rtp_llm/cpp/engine_base/stream:generate_config",
        "//rtp_llm/cpp/engine_base/stream:generate_types",
        "//rtp_llm/cpp/engine_base:worker_status_info",
        "//rtp_llm/cpp/engine_base:profiler",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/engine_base/system_prompt:system_prompt",
        "//rtp_llm/cpp/engine_base/system_prompt:system_prompt_constructor",
        "//rtp_llm/cpp/models:eplb",
        "//rtp_llm/cpp/telemetry",
        "//rtp_llm/cpp/cuda_graph:cuda_graph_base",
        "//rtp_llm/cpp/utils:tensor_debug_utils",
        "//rtp_llm/cpp/utils:profiling_scope",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:torch_cuda_oom",
        "//rtp_llm/cpp/multimodal_processor:multimodal_input_utils",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "//rtp_llm/models_py/bindings/core:op_data",
        "//rtp_llm/models_py/bindings/core:tensor_holder",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@havenask//aios/autil:json",
        "//rtp_llm/cpp/model_rpc:tensor_pb_convert",
        "@havenask//aios/autil:lock_free",
        "//rtp_llm/models_py/bindings:op_defs",
    ] + select({
        "//:using_cuda": [
            ":mtp_device_prepare_kernels",
            "//rtp_llm/models_py/bindings/cuda:bf16_gemm_op",
            "//rtp_llm/models_py/bindings/cuda/ops:standalone_ops",
            "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_bf16",
            "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_fp32",
            "//rtp_llm/models_py/bindings/cuda/kernels:dspark_confidence",
            "//rtp_llm/models_py/bindings/cuda/kernels:mtp_target_verify_prepare",
            "//rtp_llm/models_py/bindings/cuda/kernels:kernels_speculative_sampling",
            "//rtp_llm/cpp/cuda_graph:cuda_graph_impl",
        ],
        "@//:using_rocm": [
            "//rtp_llm/cpp/cuda_graph:cuda_graph_impl",
            "//rtp_llm/models_py/bindings/rocm/kernels:mtp_target_verify_prepare",
        ],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/rocm/kernels:mtp_target_verify_prepare",
        ],
    }) + torch_deps(),
    visibility = ["//visibility:public"],
)
