load("//:def.bzl", "copts")
load(
    "@arch_config//:arch_select.bzl",
    "no_block_copy_link_deps",
    "select_py_bindings",
    "torch_deps",
)

package(default_visibility = ["//:__subpackages__"])

py_test(
    name = "config_pickle_test",
    srcs = ["config_pickle_test.py"],
    data = [
        "//:rtp_compute_ops",
        "//:th_transformer_config",
    ],
    deps = [
        "//rtp_llm:device",
        "//rtp_llm:ops",
    ],
)

[
    py_test(
        name = "rtp_llm_startup_test" + suffix,
        main = "rtp_llm_startup_test.py",
        srcs = ["rtp_llm_startup_test.py"],
        data = [
            "//:rtp_compute_ops",
            "//:th_transformer",
            "//:th_transformer_config",
        ],
        deps = [
            "//rtp_llm:device",
            "//rtp_llm:ops",
        ],
        env = {"CUDA_VISIBLE_DEVICES": "", "GPU_COUNT": "0"},
        # Startup failure injection loads the native CUDA-linked engine.
        exec_properties = {"gpu": gpu, "gpu_count": "1"},
        tags = [gpu],
        target_compatible_with = select({
            config: [],
            "//conditions:default": ["@platforms//:incompatible"],
        }),
    )
    for suffix, config, gpu in [
        ("", "@//:using_cuda13_x86", "L20_CU13"),
        ("_arm", "@//:using_cuda13_arm", "SM100_ARM_CU13"),
    ]
]

cc_library(
    name = "py_utils",
    hdrs = [
        "PyUtils.h",
    ],
    srcs = [
        "PyUtils.cc",
    ],
    deps = [
        "//:rtp_compute_ops",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "config_extract",
    hdrs = ["ConfigExtract.h"],
    deps = [
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/config:mm_transport_mode",
        "//:rtp_compute_ops",
    ],
    visibility = ["//visibility:public"],
    copts = copts(),
)

cc_library(
    name = "th_transformer_config_lib",
    srcs = [
        "common/blockUtil.cc",
        "ConfigInit.cc",
    ],
    hdrs = [
        "common/blockUtil.h",
    ],
    deps = [
        ":py_utils",
        "//rtp_llm/cpp/cache:cache_types",
        "//rtp_llm/cpp/multimodal_processor:multimodal_input_class",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/config:model_config",  # Add ModelConfig implementation
        "//rtp_llm/cpp/model_utils:model_utils",
        "//rtp_llm/cpp/config:eplb_config",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:hash_util",
    ],
    copts = copts(),
    alwayslink = True,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "th_compute_lib",
    srcs = [
        "ComputeInit.cc",
        "EmbTensorObjectDecode.cc",
        "emb_local/EmbLocalBindings.cc",
    ],
    hdrs = [
        "EmbHashTensorBatch.h",
        "EmbNativeObjectApi.h",
        "EmbRegisteredArena.h",
        "EmbRegisteredWrite.h",
        "EmbTensorCodec.h",
        "EmbTensorObjectPlan.h",
        "EmbTransportCudaStreams.h",
        "emb_local/EmbHashCache.h",
        "emb_local/EmbLocalArena.h",
        "emb_local/EmbLocalIndex.h",
        "emb_local/EmbLocalShard.h",
        "emb_local/EmbLocalTransfer.h",
        "emb_local/EmbLocalTree.h",
    ],
    deps = [
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        "//rtp_llm/cpp/cache:block_info",
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:cp_slot_mapper",
        "//rtp_llm/cpp/cache:kv_cache_transfer_planner",
        "//rtp_llm/cpp/distribute:cpu_tp_broadcaster",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:debug_utils",
        "@havenask//aios/autil:base64",
        "@havenask//aios/autil:zlib",
        "@rapidjson//:rapidjson",
    ] + torch_deps() + select_py_bindings() + select({
        "@//:using_cuda12": [
            "//rtp_llm/cpp/utils:device_pin",
            "//rtp_llm/models_py/bindings/core:exec_ctx_state",
            "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
            "//rtp_llm/models_py/bindings/cuda/ops:gpu_base",
        ],
        "@//:using_rocm": ["//rtp_llm/models_py/bindings/core:exec_ctx_rocm"],
        "//conditions:default": [],
    }) + select({
        "@//:using_cuda": [
            "@local_config_cuda//cuda:cuda_headers",
            "@local_config_cuda//cuda:cudart",
        ],
        "//conditions:default": [],
    }) + no_block_copy_link_deps(),
    copts = copts(),
    alwayslink = True,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "mm_rdma_exporter_pybind",
    srcs = ["MMRdmaExporterInit.cc"],
    deps = [
        "//rtp_llm/cpp/multimodal_processor/transport/rdma:mm_rdma_exporter",
    ] + torch_deps(),
    copts = copts(),
    alwayslink = True,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "th_transformer_lib",
    srcs = [
        "init.cc",
        "common/InitEngineOps.cc",
        "multi_gpu_gpt/RtpEmbeddingOp.cc",
        "multi_gpu_gpt/RtpLLMOp.cc",
    ],
    hdrs = [
        "common/InitEngineOps.h",
        "common/blockUtil.h",
        "multi_gpu_gpt/RtpEmbeddingOp.h",
        "multi_gpu_gpt/RtpLLMOp.h",
    ],
    deps = [
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/model_rpc:model_rpc_server",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base:weights_converter",
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/utils:profiling_scope",
        "//rtp_llm/cpp/telemetry",
        "//rtp_llm/cpp/multimodal_processor:multimodal_processor",
        ":config_extract",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:signal_utils",
        "//:rtp_compute_ops",
        "@xgrammar//:xgrammar",
    ] + torch_deps() + select({
        "//:using_cuda": [
            "//rtp_llm/models_py/bindings/cuda/ops:gpu_base",
            "//rtp_llm/cpp/cuda_graph:cuda_graph_impl",
        ],
        # libth_transformer.so does NOT contain its own copy of
        # globalRuntime().  Those symbols are resolved at load-time
        # from librtp_compute_ops.so.
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_ops",
            "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
            "//rtp_llm/cpp/cuda_graph:cuda_graph_impl",
        ],
        "//conditions:default": [],
    }),
    copts = copts(),
    alwayslink = True,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "th_transformer_gpu",
    srcs = [],
    deps = [] + torch_deps(),
    copts = copts(),
    alwayslink = True,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "th_utils",
    hdrs = [
        "th_utils.h",
    ],
    deps = [
        "//rtp_llm/cpp/utils:core_utils",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
)
