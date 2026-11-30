load("//:def.bzl", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")
load("//bazel:device_defs.bzl", "device_impl_target")

test_copts = [
    "-fno-access-control",
] + copts()

cc_binary(
    name = "cuda_ipc_peer_helper",
    srcs = [
        "CudaIpcPeerHelperMain.cc",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache/connector/p2p/transfer:backend_factory",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc:cuda_ipc_backend",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/utils:time_util",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "@havenask//aios/autil:log",
    ] + device_impl_target() + torch_deps() + select({
        "//:using_cuda": ["//3rdparty:cuda_driver"],
        "//conditions:default": [],
    }),
)

cc_test(
    name = "cuda_ipc_sender_receiver_test",
    srcs = [
        "CudaIpcSenderReceiverTest.cc",
        "main.cc",
    ],
    copts = test_copts,
    data = [
        ":cuda_ipc_peer_helper",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
    deps = [
        "//rtp_llm/cpp/cache/connector/p2p/transfer:backend_factory",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:basic_types",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc:cuda_ipc_backend",
        "//rtp_llm/cpp/cache/connector/p2p/transfer/cuda_ipc:cuda_ipc_region_manager",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/utils:time_util",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "@com_google_googletest//:gtest",
        "@havenask//aios/autil:log",
        "@havenask//aios/autil:net",
    ] + device_impl_target() + torch_deps() + select({
        "//:using_cuda": ["//3rdparty:cuda_driver"],
        "//conditions:default": [],
    }),
)
