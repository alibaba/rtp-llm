load("//:def.bzl", "cc_test_wrapper", "copts")
load("//bazel:device_defs.bzl", "device_impl_target", "device_test_envs")
load("@arch_config//:arch_select.bzl", "torch_deps")

cc_test = cc_test_wrapper

test_copts = [
    "-fno-access-control",
] + copts()

cc_import(
    name = "cuda13_torch_nvshmem",
    shared_library = "@pip_gpu_cuda13_torch_torch//:site-packages/torch/lib/libtorch_nvshmem.so",
)

cc_library(
    name = "cuda13_arm_torch_runtime",
    # Torch 2.11 ARM bundles these outside the legacy torch.libs directory.
    # Test executables need explicit link and runfiles dependencies.
    srcs = [
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libarm_compute.so",
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libarm_compute_graph.so",
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libgfortran.so.5",
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libnvpl_blas_core.so.0",
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libnvpl_blas_lp64_gomp.so.0",
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libnvpl_lapack_core.so.0",
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libnvpl_lapack_lp64_gomp.so.0",
        "@pip_cuda13_arm_torch_torch//:site-packages/torch/lib/libtorch_nvshmem.so",
        "@pip_cuda13_arm_torch_nvidia_nvshmem_cu13//:site-packages/nvidia/nvshmem/lib/libnvshmem_host.so.3",
    ],
)

cuda13_torch_link_deps = select({
    "@//:using_cuda13_x86": [
        ":cuda13_torch_nvshmem",
    ],
    "@//:using_cuda13_arm": [
        ":cuda13_arm_torch_runtime",
    ],
    "//conditions:default": [],
})

device_runtime_deps = device_impl_target() + select({
    "@//:using_cuda": [
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
    "//conditions:default": [],
})

_batch_stream_processor_gpu_deps = select({
    "@//:using_rocm": [
        "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        "@local_config_rocm//rocm:rocm_headers",
        "@local_config_rocm//rocm:rocm",
    ],
    "//conditions:default": [
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
})

cc_library(
    name = "mock_engine",
    hdrs = [
        "MockEngine.h",
    ],
    srcs = [
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base:weights_converter",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + device_runtime_deps + cuda13_torch_link_deps + select({
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        ],
        "//conditions:default": [],
    }),
    alwayslink = 1,
    visibility = ["//visibility:public"],
)

cc_test(
    name = "normal_output_dispatcher_test",
    srcs = ["NormalOutputDispatcherTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/normal_engine",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "batch_stream_processor_test",
    srcs = glob([
        "NormalBatchStreamProcessorTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/cuda_graph:cuda_graph_base",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/observability:execution_recorder",
        "//rtp_llm/cpp/metrics",
        "@havenask//aios/kmonitor:kmonitor_client_cpp",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _batch_stream_processor_gpu_deps + torch_deps() + cuda13_torch_link_deps,
    env = device_test_envs(),
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "engine_test",
    srcs = glob([
        "EngineTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps = [
        ":mock_engine",
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/normal_engine:agreed_dp_decode_coordinator",
        "//rtp_llm/cpp/telemetry",
        "@io_opentelemetry_cpp//exporters/memory:in_memory_span_exporter",
        "//rtp_llm/cpp/metrics",
        "@havenask//aios/kmonitor:kmonitor_client_cpp",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = device_test_envs(),
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "recording_engine_test",
    srcs = ["RecordingEngineTest.cc"],
    copts = test_copts,
    deps = [":mock_engine", "//rtp_llm/cpp/observability:execution_recorder"] + cuda13_torch_link_deps,
    env = device_test_envs(),
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "async_runner_test",
    srcs = [
        "AsyncRunnerTest.cc",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + device_runtime_deps + cuda13_torch_link_deps,
    env = device_test_envs(),
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

# The executor caches RTP_LLM_STREAM_ASYNC, so test both settings in fresh processes.
[
    cc_test(
        name = "engine_stop_{}_test".format(mode),
        srcs = ["EngineStopTest.cc"],
        copts = test_copts,
        env = select({
            "@//:using_rocm": {
                "TEST_USING_DEVICE": "ROCM",
                "RTP_LLM_STREAM_ASYNC": stream_async,
                "RTP_LLM_DEVICE_INPUT": "0",
            },
            "//conditions:default": {
                "TEST_USING_DEVICE": "CUDA",
                "LD_PRELOAD": "libtorch_cpu.so",
                "RTP_LLM_STREAM_ASYNC": stream_async,
                "RTP_LLM_DEVICE_INPUT": "0",
            },
        }),
        exec_properties = {"gpu": "L20_CU13"},
        tags = ["L20_CU13"],
        deps = [
            ":mock_engine",
            "//rtp_llm/cpp/distribute:cpu_tp_broadcaster",
            "//rtp_llm/cpp/normal_engine:agreed_dp_decode_coordinator",
        ] + cuda13_torch_link_deps,
    )
    for mode, stream_async in [
        ("sync", "0"),
        ("async", "1"),
    ]
]
cc_test(
    name = "deferred_engine_start_test",
    srcs = ["DeferredEngineStartTest.cc"],
    copts = test_copts,
    deps = [
        ":mock_engine",
        "//rtp_llm/cpp/model_rpc:model_rpc_server",
        "@havenask//aios/autil:base64",
        "@havenask//aios/autil:zlib",
    ] + cuda13_torch_link_deps,
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "rpc_startup_test",
    srcs = ["RpcStartupTest.cc"],
    copts = test_copts,
    deps = [
        ":mock_engine",
        "//rtp_llm/cpp/pybind:th_transformer_lib",
        "@havenask//aios/autil:base64",
        "@havenask//aios/autil:zlib",
    ] + cuda13_torch_link_deps,
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "agreed_dp_decode_coordinator_test",
    srcs = ["AgreedDpDecodeCoordinatorTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/normal_engine:agreed_dp_decode_coordinator",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_binary(
    name = "agreed_dp_decode_coordinator_test_bindings",
    testonly = True,
    srcs = ["AgreedDpDecodeCoordinatorTestBindings.cc"],
    copts = copts(),
    deps = ["//rtp_llm/cpp/normal_engine:agreed_dp_decode_coordinator"] + torch_deps(),
    linkshared = True,
)

py_test(
    name = "agreed_dp_decode_coordinator_test_py",
    srcs = ["agreed_dp_decode_coordinator_test.py"],
    main = "agreed_dp_decode_coordinator_test.py",
    data = [":agreed_dp_decode_coordinator_test_bindings"],
    deps = ["//rtp_llm:torch"],
    size = "medium",
)

cc_test(
    name = "mtp_target_logprobs_test",
    srcs = ["MtpTargetLogprobsTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/normal_engine",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + device_runtime_deps + cuda13_torch_link_deps,
    env = device_test_envs(),
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)
