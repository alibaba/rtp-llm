load("//:def.bzl", "cc_test_wrapper", "copts")
load("@arch_config//:arch_select.bzl", "telemetry_test_deps", "torch_deps")
load("//bazel:device_defs.bzl",
    "device_impl_target", "device_test_envs")

cc_test = cc_test_wrapper

cc_import(
    name = "cuda13_torch_nvshmem",
    shared_library = "@pip_gpu_cuda13_torch_torch//:site-packages/torch/lib/libtorch_nvshmem.so",
)

cuda13_torch_link_deps = select({
    "@//:using_cuda13_x86": [
        ":cuda13_torch_nvshmem",
    ],
    "//conditions:default": [],
})

test_copts = [
    "-fno-access-control",
] + copts()

py_test(
    name = "rpc_error_code_proto_test",
    size = "small",
    srcs = ["rpc_error_code_proto_test.py"],
    deps = [
        "//rtp_llm:protobuf",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
    ],
)

py_test(
    name = "speculative_logprobs_wire_compat_test",
    srcs = ["speculative_logprobs_wire_compat_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:config_ops",
        "//rtp_llm:pydantic",
        "//rtp_llm:protobuf",
        "//rtp_llm:testlib",
        "//rtp_llm:torch",
        "//rtp_llm:utils",
        "//rtp_llm/cpp/model_rpc:model_rpc_client",
        "//rtp_llm/cpp/model_rpc/proto:flexlb_schedule_service_py_proto",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
        "//rtp_llm/server:server",
    ],
    data = ["//:th_transformer"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
    timeout = "short",
)

py_test (
    name = "model_rpc_client_test",
    srcs = ["model_rpc_client_test.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm:pydantic",
        "//rtp_llm:testlib",
        "//rtp_llm:torch",
        "//rtp_llm:utils",
        "//rtp_llm/cpp/model_rpc:model_rpc_client",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
        "//rtp_llm/test/model_test/test_util",
    ] + telemetry_test_deps(),
    data = [
        "//:th_transformer",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

test_deps = [
    "//rtp_llm/cpp/testing:device_test_utils",
    "//rtp_llm/cpp/models:models",
    "//rtp_llm/cpp/config:config_modules",
    "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
    "//rtp_llm/cpp/model_rpc:model_rpc_server",
    "//rtp_llm/cpp/normal_engine:normal_engine",
    "//rtp_llm/cpp/testing:test_log_capture",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
    "@havenask//aios/autil:base64",
    "@havenask//aios/autil:zlib",
] + torch_deps() + device_impl_target() + cuda13_torch_link_deps

# cc_test(
#     name = "model_rpc_server_test",
#     srcs = [
#         "RpcServerTest.cc",
#     ],
#     copts = test_copts,
#     deps = [
#         "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
#         "//rtp_llm/cpp:components",
#         "@com_google_googletest//:gtest",
#         "@com_google_googletest//:gtest_main",
#         "//rtp_llm/cpp/model_rpc:model_rpc_server",
#         "//rtp_llm/cpp/utils:utils",
#     ] + torch_deps(),
# )

cc_test(
    name = "prefill_request_logger_test",
    srcs = ["PrefillRequestLoggerTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/model_rpc:prefill_request_logger",
        "@com_google_protobuf//:protobuf",
        "@com_google_googletest//:gtest_main",
    ],
)

py_test(
    name = "replay_request_test",
    srcs = ["replay_request_test.py"],
    deps = ["//rtp_llm/cpp/model_rpc:replay_request_lib"],
)

cc_test(
    name = "local_rpc_server_test",
    srcs = ["LocalRpcServerTest.cc"],
    copts = test_copts,
    deps = test_deps + ["@io_opentelemetry_cpp//exporters/memory:in_memory_span_exporter"],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "generate_context_lifecycle_test",
    srcs = [
        "GenerateContextLifecycleTest.cc",
        "RpcHandlerLifecycleTest.cc",
    ],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
    ],
    env = {},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "query_converter_test",
    srcs = [
        "QueryConverterTest.cc",
    ],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/models:logits_processor",
    ],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "query_converter_logprobs_test",
    srcs = [
        "QueryConverterLogprobsTest.cc",
    ],
    copts = test_copts,
    deps = test_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "broadcast_manager_test",
    srcs = [
        "BroadcastManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/model_rpc:broadcast_manager",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@havenask//aios/autil:net",
    ],
    env = {},
)

cc_test(
    name = "recent_cache_key_window_test",
    srcs = [
        "RecentCacheKeyWindowTest.cc",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:recent_cache_key_window",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "rpc_writer_cancellation_test",
    srcs = [
        "RpcWriterCancellationTest.cc",
    ],
    copts = test_copts,
    deps = test_deps + [
        "@io_opentelemetry_cpp//exporters/memory:in_memory_span_exporter",
    ],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "rpc_server_runtime_meta_test",
    srcs = [
        "RpcServerRuntimeMetaTest.cc",
    ],
    copts = test_copts,
    deps = test_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "rpc_pool_test",
    srcs = ["RPCPoolTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/model_rpc:model_rpc_pool",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "decode_rpc_server_test",
    srcs = ["DecodeRpcServerTest.cc"],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "@havenask//aios/autil:net",
    ],
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "p2p_model_rpc_test",
    srcs = [
        "DecodeRpcServerTest.cc",
        "PrefillRpcServerTest.cc",
        "RemoteRpcServiceImplTest.cc",
        "PrefillServerCallerTest.cc",
        "PDRequestUtilsTest.cc",
        "RpcTimeoutUtilsTest.cc",
    ],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "@havenask//aios/autil:net",
        "@io_opentelemetry_cpp//exporters/memory:in_memory_span_exporter",
        "//rtp_llm/cpp/cache/connector/p2p:components",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan_glue",
        "//rtp_llm/cpp/normal_engine/test:mock_engine",
        "@havenask//aios/autil:scope",
    ],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

# Two exec processes with real GPU caches and P2P transport; only model execution is stubbed.
# RDMA is opt-in through P2P_SMOKE_TRANSPORT=rdma and P2P_SMOKE_HOST=<interface IP>.
cc_test(
    name = "p2p_generate_stream_smoke_test",
    srcs = ["P2PGenerateStreamSmokeTest.cc"],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "@havenask//aios/autil:net",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
    timeout = "moderate",
)

# Manual two-host TCP/GPU connector integration suite. Each host runs two
# logical ranks; see docs/backend/p2p_multi_rank_transfer_tests.md for setup.
cc_test(
    name = "p2p_multi_rank_transfer_test",
    srcs = ["P2PMultiRankTransferTest.cc"],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/cache/connector/p2p:connector",
        "//rtp_llm/cpp/cache/connector/p2p/test:mock_generate_stream",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/tcp:tcp_backend",
        "//rtp_llm/models_py/bindings/cuda:cuda_host_utils",
        "@havenask//aios/autil:net",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["manual"],
    timeout = "long",
)

cc_test(
    name = "response_buffer_test",
    srcs = ["ResponseBufferTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/model_rpc:response_buffer",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "stage_peer_groups_test",
    srcs = ["StagePeerGroupsTest.cc"],
    copts = test_copts,
    deps = test_deps,
    env = {},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "registered_cache_staging_test",
    srcs = ["RegisteredCacheStagingTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/model_rpc:registered_cache_staging",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {},
    tags = ["L20_CU13"],
    exec_properties = {"gpu": "L20_CU13"},
)

cc_test(
    name = "shutdown_coordinator_test",
    srcs = ["ShutdownCoordinatorTest.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/model_rpc:shutdown_coordinator",
        "@com_google_googletest//:gtest_main",
    ],
    timeout = "short",
)
