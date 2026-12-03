load("//:def.bzl", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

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
    hdrs = glob([
        "*.h",
        "speculative/*.h",
    ]),
    srcs = glob([
        "*.cc",
        "speculative/*.cc",
    ]),
    deps = [
        "//rtp_llm/cpp/config:role_types",
        "//rtp_llm/cpp/distribute:cpu_tp_broadcaster",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/engine_base:engine_base",
        "//rtp_llm/cpp/utils:device_pin",
        "//rtp_llm/cpp/engine_base/stream:generate_config",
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
        "@havenask//aios/autil:lock_free",
    ] + select({
        "//:using_cuda": [
            "//rtp_llm/models_py/bindings/cuda:bf16_gemm_op",
            "//rtp_llm/models_py/bindings/cuda/ops:standalone_ops",
            "//rtp_llm/models_py/bindings/cuda/kernels:deepselect_fp32",
            "//rtp_llm/models_py/bindings/cuda/kernels:dspark_confidence",
            "//rtp_llm/models_py/bindings/cuda/kernels:dspark_ngram",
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
    }),
    visibility = ["//visibility:public"],
)
