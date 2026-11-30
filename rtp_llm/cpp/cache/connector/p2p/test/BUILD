load("//:def.bzl", "cc_test_wrapper", "copts")

load("//bazel:device_defs.bzl", "device_impl_target")

test_copts = [
    "-fno-access-control",
] + copts()

cc_library(
    name = "test_rpc_server",
    srcs = [
        "TestRpcServer.cc",
    ],
    hdrs = [
        "TestRpcServer.h",
    ],
    deps = [
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
    ],
    copts = test_copts,
)

cc_library(
    name = "mock_generate_stream",
    visibility = [
        "//rtp_llm/cpp/cache/test:__pkg__",
        "//rtp_llm/cpp/model_rpc/test:__pkg__",
    ],
    hdrs = [
        "MockGenerateStream.h",
    ],
    deps = [
        "//rtp_llm/cpp/cache/connector:connector_base",
        "//rtp_llm/cpp/engine_base/stream:stream",
    ],
    copts = test_copts,
)

cc_test_wrapper(
    name = "asymmetric_tp_util_test",
    srcs = ["AsymmetricTpUtilTest.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/cache/connector/p2p:asymmetric_tp_util",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "components_test",
    srcs = [
        "main.cc",
        "P2PBroadcastClientTest.cc",
        "DecodeLoadHelperTest.cc",
        "ComputedLayerCacheBufferTest.cc",
        "LayerCacheBufferUtilFilterTest.cc",
        "StoreWaitContextTest.cc",
        "P2PConnectorResourceStoreTest.cc",
        "PrefillResultStoreTest.cc",
    ],
    deps = [
        ":mock_generate_stream",
        ":test_rpc_server",
        "//rtp_llm/cpp/cache/connector/p2p:components",
        "//rtp_llm/cpp/utils:rpc_completion_queue",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan_glue",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
    ] + device_impl_target(),
    copts = test_copts,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "p2p_connector_test",
    srcs = [
        "P2PConnectorTest.cc",
        "main.cc",
    ],
    deps = [
        ":mock_generate_stream",
        ":test_rpc_server",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan_glue",
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/engine_base/stream",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
    ] + device_impl_target(),
    copts = test_copts,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "p2p_connector_scheduler_test",
    srcs = [
        "KVCacheManagerP2PReadTest.cc",
        "P2PQueueSaturationTest.cc",
        "P2PConnectorSchedulerTest.cc",
        "main.cc",
    ],
    deps = [
        ":mock_generate_stream",
        ":test_rpc_server",
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache:coordinator_cache_manager",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan_glue",
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
    ] + device_impl_target(),
    copts = test_copts,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "p2p_connector_worker_test",
    srcs = [
        "P2PConnectorWorkerTest.cc",
        "main.cc",
    ],
    deps = [
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
    ] + device_impl_target(),
    copts = test_copts,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "p2p_connector_worker_decode_lease_test",
    srcs = [
        "DecodeLeaseMemoryTest.cc",
        "P2PConnectorWorkerDecodeLeaseTest.cc",
        "main.cc",
    ],
    deps = [
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache:coordinator_cache_manager",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "@com_google_googletest//:gtest",
        "//rtp_llm/cpp/testing:device_test_utils",
    ] + device_impl_target(),
    copts = test_copts,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "p2p_connector_bidirectional_test",
    srcs = [
        "P2PConnectorBidirectionalTest.cc",
        "main.cc",
    ],
    deps = [
        ":mock_generate_stream",
        "//rtp_llm/cpp/cache:coordinator_cache_manager",
        "//rtp_llm/cpp/cache/connector/p2p:components",
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc:cuda_ipc_region_manager",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/cpp/utils:time_util",
        "@com_google_googletest//:gtest",
    ] + device_impl_target() + select({
        "//:using_cuda": ["//3rdparty:cuda_driver"],
        "//conditions:default": [],
    }),
    copts = test_copts,
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_binary(
    name = "p2p_nvlink_benchmark",
    srcs = [
        "P2PNvlinkBenchmarkMain.cc",
    ],
    deps = [
        ":mock_generate_stream",
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/cache:coordinator_cache_manager",
        "//rtp_llm/cpp/cache/connector/p2p:components",
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:backend_factory",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc:cuda_ipc_backend",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "//rtp_llm/cpp/utils:time_util",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
    ] + device_impl_target() + select({
        "//:using_cuda": ["//3rdparty:cuda_driver"],
        "//conditions:default": [],
    }),
    copts = test_copts,
)
