load("//:def.bzl", "copts")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "cuda_ipc_region_manager",
    hdrs = ["CudaIpcRegionManager.h"],
    srcs = ["CudaIpcRegionManager.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/utils:core_utils",
    ] + select({
        "//:using_cuda": ["//3rdparty:cuda_driver"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_ipc_task_context",
    hdrs = ["CudaIpcTaskContext.h"],
    srcs = ["CudaIpcTaskContext.cc"],
    copts = copts(),
    deps = [
        ":cuda_ipc_region_manager",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:transfer_metric",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/proto:cuda_ipc_service_cc_proto",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:time_util",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_ipc_transfer_service",
    hdrs = ["CudaIpcTransferService.h"],
    srcs = ["CudaIpcTransferService.cc"],
    copts = copts(),
    deps = [
        ":cuda_ipc_region_manager",
        ":cuda_ipc_task_context",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/proto:cuda_ipc_service_cc_proto",
        "//rtp_llm/cpp/utils:core_utils",
        "@havenask//aios/autil:lock_free",
        "@havenask//aios/autil:thread",
    ] + select({
        "//:using_cuda": ["//3rdparty:cuda_driver"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_ipc_backend",
    hdrs = [
        "CudaIpcKVCacheSender.h",
        "CudaIpcKVCacheReceiver.h",
    ],
    srcs = [
        "CudaIpcKVCacheSender.cc",
        "CudaIpcKVCacheReceiver.cc",
    ],
    copts = copts(),
    deps = [
        ":cuda_ipc_region_manager",
        ":cuda_ipc_transfer_service",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:arpc_dep",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:transfer_metric",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc/proto:cuda_ipc_service_cc_proto",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/tcp:tcp_transfer_service",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:time_util",
        "@havenask//aios/network/arpc:arpc",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "cuda_ipc_backend_factory",
    hdrs = ["CudaIpcBackendFactory.h"],
    srcs = ["CudaIpcBackendFactory.cc"],
    copts = copts(),
    deps = [
        ":cuda_ipc_backend",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:tcp_backend_factory",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:transfer_backend_factory_interface",
        "//rtp_llm/cpp/utils:core_utils",
    ],
    visibility = ["//visibility:public"],
)
