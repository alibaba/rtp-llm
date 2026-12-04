load("//:def.bzl", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

package(default_visibility = ["//rtp_llm/cpp/cache/connector/p2p:__subpackages__"])

cc_library(
    name = "p2p_connector_config",
    hdrs = ["P2PConnectorConfig.h"],
    deps = [
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:transfer_backend_config",
        "//rtp_llm/cpp/config:config_modules",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "layer_cache_buffer",
    hdrs = [
        "LayerCacheBuffer.h",
        "LayerCacheBufferUtil.h",
    ],
    srcs = [
        "LayerCacheBuffer.cc",
        "LayerCacheBufferUtil.cc",
    ],
    deps = [
        ":layer_block_converter",
        ":p2p_connector_config",
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:cp_slot_mapper",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        "//rtp_llm/cpp/cache:tp_cache_transfer_layout",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "@havenask//aios/autil:thread",
    ],
    visibility = ["//visibility:public"],
)

cc_library(
    name = "layer_block_converter",
    srcs = [
    ],
    hdrs = [
        "LayerBlockConverter.h",
        "LayerBlockConverterImpl.h",
    ],
    deps = [
        ":p2p_connector_config",
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "metrics",
    srcs = [
        "P2PConnectorMetrics.cc",
    ],
    hdrs = [
        "P2PConnectorMetrics.h",
    ],
    visibility = [
        "//rtp_llm/cpp/engine_base/stream:__pkg__",
        "//rtp_llm/cpp/model_rpc:__pkg__",
    ],
    deps = [
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/utils:error_code",
        "//rtp_llm/cpp/utils:time_util",
    ]
)

cc_library(
    name = "asymmetric_tp_util",
    srcs = ["AsymmetricTpUtil.cc"],
    hdrs = ["AsymmetricTpUtil.h"],
    copts = copts(),
    deps = ["//rtp_llm/cpp/utils:core_utils"],
    visibility = [
        "//rtp_llm/cpp/cache/connector/p2p/test:__pkg__",
        "//rtp_llm/cpp/model_rpc:__pkg__",
    ],
)

cc_library(
    name = "components",
    srcs = [
        "P2PBroadcastClient.cc",
        "DecodeLoadHelper.cc",
        "DecodeWriteHelper.cc",
        "ComputedLayerCacheBuffer.cc",
        "P2PConnectorResourceStore.cc",
        "PrefillResultStore.cc",
        "StoreWaitContext.cc",
    ],
    hdrs = [
        "P2PBroadcastClient.h",
        "P2PNotification.h",
        "DecodeLoadHelper.h",
        "DecodeWriteHelper.h",
        "P2PWriteRpcUtil.h",
        "ComputedLayerCacheBuffer.h",
        "P2PConnectorResourceStore.h",
        "PrefillResultStore.h",
        "StoreWaitContext.h",
    ],
    deps = [
        ":layer_cache_buffer",
        ":metrics",
        "//rtp_llm/cpp/cache/connector:connector_base",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/model_rpc:broadcast_manager",
        "//rtp_llm/cpp/model_rpc:model_rpc_pool",
        "//rtp_llm/cpp/model_rpc:rpc_error_code",
        "//rtp_llm/cpp/model_rpc:tensor_pb_convert",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/engine_base/stream:complete_token_ids",
        "//rtp_llm/cpp/engine_base/stream:generate_types",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:grpc_address_util",
        "//rtp_llm/cpp/utils:rpc_completion_queue",
        "//rtp_llm/cpp/utils:time_util",
        "@havenask//aios/autil:thread",
    ] + torch_deps(),
    visibility = ["//visibility:public"],
)

cc_library(
    name = "connector",
    srcs = [
        "P2PConnectorAsyncContext.cc",
        "P2PSchedulerPrefillRead.cc",
        "P2PSchedulerDecodeRead.cc",
        "P2PSchedulerDecodeWrite.cc",
        "P2PSchedulerPrefillWrite.cc",
        "P2PWorkerPrefillRead.cc",
        "P2PWorkerDecodeRead.cc",
        "P2PWorkerDecodeWrite.cc",
        "P2PWorkerPrefillWrite.cc",
        "P2PWriteWorkerUtil.cc",
        "P2PWritebackPlanner.cc",
        "P2PWritebackResourceUtil.cc",
        "P2PConnectorBackend.cc",
        "P2PConnector.cc",
        "P2PConnectorPrefill.cc",
        "P2PConnectorDecode.cc",
    ],
    hdrs = [
        "DecodeTargetWriteLease.h",
        "P2PConnectorAsyncContext.h",
        "P2PConnectorBackend.h",
        "P2PConnectorConfig.h",
        "P2PConnectorDecode.h",
        "P2PConnectorPrefill.h",
        "P2PSchedulerPrefillRead.h",
        "P2PSchedulerDecodeRead.h",
        "P2PSchedulerDecodeWrite.h",
        "P2PSchedulerPrefillWrite.h",
        "P2PWorkerPrefillRead.h",
        "P2PWorkerDecodeRead.h",
        "P2PWorkerDecodeWrite.h",
        "P2PWorkerPrefillWrite.h",
        "P2PWriteWorkerUtil.h",
        "P2PWritebackPlanner.h",
        "P2PWritebackResourceUtil.h",
        "P2PWorkerRoute.h",
        "P2PConnector.h",
    ],
    deps = [
        ":components",
        ":p2p_key_util",
        "//rtp_llm/cpp/metrics:metrics",
        ":layer_block_converter",
        ":layer_cache_buffer",
        ":metrics",
        ":p2p_connector_config",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan_glue",
        "//rtp_llm/cpp/cache:cache_async_context",
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/cache/block_tree_cache:block_tree_cache",
        "//rtp_llm/cpp/utils:grpc_address_util",
        "//rtp_llm/cpp/cache/connector:connector_base",
        "//rtp_llm/cpp/model_rpc:rpc_error_code",
        "//rtp_llm/cpp/model_rpc:tensor_pb_convert",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:rpc_completion_queue",
        "//rtp_llm/cpp/utils:time_util",
        "@havenask//aios/autil:scope",
        "@havenask//aios/autil:thread",
        "@havenask//aios/autil:net",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:backend_factory",
    ],
    visibility = ["//visibility:public"],
)

# 无依赖的纯头：传输 key 的唯一生成点。独立成 target，让只需要它的测试
# 不必链接整个 connector（后者会拖入 device / transfer backend）。
cc_library(
    name = "p2p_key_util",
    hdrs = ["P2PKeyUtil.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
)
