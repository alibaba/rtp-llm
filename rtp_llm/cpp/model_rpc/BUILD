load("//:def.bzl", "copts")
load("@arch_config//:arch_select.bzl", "embedding_arpc_deps", "requirement", "torch_deps")

requirement([
    "grpcio",
])

embedding_arpc_deps()

cc_library(
    name = "tensor_pb_convert",
    srcs = ["TensorPbConvert.cc"],
    hdrs = ["TensorPbConvert.h"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

# Lean multimodal protobuf converter shared with multimodal_processor without a dependency cycle.
cc_library(
    name = "multimodal_pb_converter",
    srcs = ["MultimodalPbConverter.cc"],
    hdrs = ["MultimodalPbConverter.h"],
    copts = copts(),
    deps = [
        ":tensor_pb_convert",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/multimodal_processor:multimodal_types",
        "//rtp_llm/cpp/utils:error_code",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "rpc_error_code",
    hdrs = [
        "RpcErrorCode.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/utils:error_code",
        "@grpc//:grpc++",
    ],
)

cc_library(
    name = "model_rpc_pool",
    srcs = [],
    hdrs = ["RPCPool.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/utils:core_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)


cc_library(
    name = "prefill_request_logger",
    srcs = ["PrefillRequestLogger.cc"],
    hdrs = ["PrefillRequestLogger.h"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/utils:core_utils",
        "@com_google_protobuf//:protobuf",
    ],
    visibility = ["//visibility:public"],
)


cc_library(
    name = "registered_cache_staging",
    srcs = ["RegisteredCacheStaging.cc"],
    hdrs = ["RegisteredCacheStaging.h"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/cache:tp_cache_transfer_layout",
        "//rtp_llm/cpp/cache:cache_types",
        # MemoryUtil.h lives in the interface target; the full cache_store
        # umbrella drags libcache_store_base.so (whose execNoBlockCopy /
        # isRuntimeInitialized are resolved only at rtp_compute_ops load
        # time) into every consumer's link closure and breaks test binaries.
        "//rtp_llm/cpp/disaggregate/cache_store:cache_store_interface",
        "//rtp_llm/cpp/utils:core_utils",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "model_rpc_server",
    srcs = glob(
        ["*.cc"],
        exclude = [
            "TensorPbConvert.cc",
            "MultimodalPbConverter.cc",
            "ResponseBuffer.cc",
            "PrefillRequestLogger.cc",
            "RegisteredCacheStaging.cc",
            "ShutdownCoordinator.cc",
        ],
    ),
    hdrs = glob(
        ["*.h"],
        exclude = [
            "RPCPool.h",
            "PrefillRequestLogger.h",
            # Owned by :response_buffer so its public header has a single cc_library.
            "ResponseBuffer.h",
            "ShutdownCoordinator.h",
        ],
    ),
    visibility = ["//visibility:public"],
    deps = [
        ":embedding_arpc_deps",
        ":model_rpc_pool",
        ":response_buffer",
        ":prefill_request_logger",
        ":registered_cache_staging",
        ":shutdown_coordinator",
        ":rpc_error_code",
        ":tensor_pb_convert",
        "//rtp_llm/cpp/cache:cache_types",
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        "//rtp_llm/cpp/cache:kv_cache_transfer_planner",
        "//rtp_llm/cpp/cache:cp_slot_mapper",
        "//rtp_llm/cpp/cache/connector/p2p:metrics",
        "//rtp_llm/cpp/config:rank_layout",
        "//rtp_llm/cpp/config:stage_layer_range",
        "//rtp_llm/cpp/cache/connector/p2p:asymmetric_tp_util",
        "//rtp_llm/cpp/disaggregate/cache_store",
        "//rtp_llm/cpp/engine_base:profiler",
        "//rtp_llm/cpp/engine_base/stream:generate_types",
        "//rtp_llm/cpp/metrics",
        "//rtp_llm/cpp/multimodal_processor",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/utils:atomic_util",
        "//rtp_llm/cpp/utils:deferred_completion_queue_drainer",
        "//rtp_llm/cpp/utils:grpc_address_util",
        "//rtp_llm/cpp/utils:rpc_completion_queue",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:device_pin",
        "//rtp_llm/cpp/utils:kv_cache_utils",
        "//rtp_llm/cpp/utils:hash_util",
        "//rtp_llm/cpp/utils:torch_cuda_oom",
        "//rtp_llm/cpp/multimodal_processor:mm_processor_config",
        "//rtp_llm/cpp/telemetry",
        "//rtp_llm/cpp/utils:profiling_scope",
        "@havenask//aios/autil:scope",
    ],
)

py_library(
    name = "model_rpc_client",
    srcs = ["model_rpc_client.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":grpcio",
        ":replay_request_lib",
        # model_rpc_client.py top-level hard-imports rtp_llm.telemetry; do not
        # rely on consumers' transitive closures to provide it.
        "//rtp_llm:telemetry",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
        "//rtp_llm/server:request_headers",
    ],
)

py_library(
    name = "replay_request_lib",
    srcs = ["replay_request.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":grpcio",
        "//rtp_llm:protobuf",
        "//rtp_llm:torch",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
    ],
)

cc_library(
    name = "broadcast_manager",
    srcs = [],
    hdrs = ["BroadcastManager.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":model_rpc_pool",
        ":rpc_error_code",
        ":registered_cache_staging",
        "//rtp_llm/cpp/utils:rpc_completion_queue",
    ],
)

cc_library(
    name = "response_buffer",
    srcs = ["ResponseBuffer.cc"],
    hdrs = ["ResponseBuffer.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/utils:core_utils",
        # ResponseBuffer.h includes <grpcpp/...> and exposes grpc:: types in
        # its public interface; declare grpc explicitly instead of relying on
        # the proto target's transitive dependency.
        "@grpc//:grpc++",
        "@havenask//aios/autil:time",
    ],
)

cc_library(
    name = "shutdown_coordinator",
    srcs = ["ShutdownCoordinator.cc"],
    hdrs = ["ShutdownCoordinator.h"],
    copts = copts(),
    deps = ["//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto"],
    visibility = ["//visibility:public"],
)
