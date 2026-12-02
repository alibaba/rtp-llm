load("//:def.bzl", "copts")

config_setting(
    name = "KVCM_INTERNAL",
    values = {"copt": "-DKVCM_INTERNAL=1"},
)

config_setting(
    name = "RECO_INTERNAL",
    values = {"copt": "-DRECO_INTERNAL=1"},
)

cc_library(
    name = "sdk_buffer_safety",
    hdrs = ["SdkBufferSafety.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "sdk_client",
    srcs = ["SdkClient.cc"],
    hdrs = ["SdkClient.h"],
    copts = copts(),
    deps = [
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client",
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client_headers",
    ],
)

cc_library(
    name = "sdk_write_session",
    hdrs = ["KVCMWriteTransaction.h", "SdkWriteSession.h"],
    visibility = ["//rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm:__subpackages__"],
    deps = [
        ":replica_proof",
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client_headers",
    ],
)

cc_library(
    name = "worker_payload_proof",
    hdrs = ["WorkerPayloadProof.h"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "replica_proof",
    hdrs = ["ReplicaProof.h"],
    deps = [":worker_payload_proof"],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "kvcm_storage_backend",
    srcs = ["//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:RtpKVCMStorage.cc"],
    hdrs = [
        "//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:RtpKVCMStorage.h",
        "//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:RtpStorageChannel.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":client",
        ":group_policy",
        ":replica_proof",
        ":sdk_write_session",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache:block_tree_task_pool",
        "//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:rtp_storage_backend",
        "//rtp_llm/cpp/cache/block_tree_cache:transfer_common",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/model_rpc:broadcast_manager",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings/core:types",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "@havenask//aios/autil:env_util",
        "@havenask//aios/autil:json",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
)

cc_library(
    name = "group_policy",
    srcs = ["GroupPolicy.cc"],
    hdrs = ["GroupPolicy.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client_headers",
        "//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:rtp_storage_backend",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_library(
    name = "config",
    srcs = ["KVCMConfig.cc"],
    hdrs = ["KVCMConfig.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = ["@havenask//aios/autil:json"],
)

cc_library(
    name = "client",
    srcs = [
        "ClientFactory.cc",
        "ClientWrapper.cc",
    ],
    hdrs = [
        "ClientFactory.h",
        "ClientWrapper.h",
        "KVCMConfig.h",
    ],
    copts = copts(),
    visibility = ["//rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm:__subpackages__"],
    deps = [
        ":config",
        ":subscriber",
        ":sdk_buffer_safety",
        ":sdk_client",
        "//rtp_llm/cpp/cache/events:kvcm_discovery_proto",
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client",
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client_headers",
        "//rtp_llm/cpp/cache:storage_3fs",
        "@grpc//:grpc++",
    ],
)

cc_library(
    name = "subscriber",
    srcs = ["VIPServerSubscriber.cc"],
    hdrs = [
        "DirectSubscriber.h",
        "Subscriber.h",
        "VIPServerSubscriber.h",
    ],
    copts = copts(),
    visibility = [
        "//rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm:__subpackages__",
        "//rtp_llm/cpp/cache/events:__pkg__",
    ],
    deps = [
        "//rtp_llm/cpp/utils:core_utils",
        "@havenask//aios/autil:env_util",
        "@havenask//aios/autil:lock_free",
    ] + select({
        ":KVCM_INTERNAL": ["@vipserver"],
        ":RECO_INTERNAL": ["@vipserver"],
        "//conditions:default": [],
    }),
)

exports_files(
    ["VIPServerSubscriber.cc", "VIPServerSubscriber.h", "Subscriber.h"],
    visibility = ["//rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/test:__pkg__"],
)
