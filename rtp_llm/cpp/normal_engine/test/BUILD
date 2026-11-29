load("//:def.bzl", "cc_test_wrapper", "copts")
load("//bazel:device_defs.bzl", "device_impl_target", "device_test_envs")
load("@rtp_llm//bazel:defs.bzl", "torch_deps")

cc_test = cc_test_wrapper

test_copts = [
    "-fno-access-control",
] + copts()

alias(
    name = "cuda13_torch_nvshmem",
    actual = "@torch//:torch",
)

cuda13_torch_link_deps = select({
    "@//:using_cuda13_x86": [
        ":cuda13_torch_nvshmem",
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
    ] + torch_deps() + device_runtime_deps + cuda13_torch_link_deps,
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
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + device_runtime_deps + cuda13_torch_link_deps,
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
    ] + torch_deps() + cuda13_torch_link_deps,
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
            },
            "//conditions:default": {
                "TEST_USING_DEVICE": "CUDA",
                "LD_PRELOAD": "libtorch_cpu.so",
                "RTP_LLM_STREAM_ASYNC": stream_async,
            },
        }),
        exec_properties = {"gpu": "L20_CU13"},
        tags = ["L20_CU13"],
        deps = [":mock_engine"] + cuda13_torch_link_deps,
    )
    for mode, stream_async in [
        ("sync", "0"),
        ("async", "1"),
    ]
]

# Original Native A10 compatibility declaration; unchanged fixture/data/env/dependency contract.
cc_library(
    name = "mock_engine_native_a10",
    hdrs = [
        "MockEngine.h"
    ],
    srcs = [
    ],
    copts = test_copts,
    deps =  [
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base:weights_converter",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    alwayslink = 1,
    visibility = ["//visibility:public"],
)

# Original Native A10 compatibility declaration; unchanged fixture/data/env/dependency contract.
cc_test(
    name = "normal_output_dispatcher_test_native_a10",
    srcs = ["NormalOutputDispatcherTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    exec_properties = {'test.gpu':'A10'},
    tags = ["A10"],
)

# Original Native A10 compatibility declaration; unchanged fixture/data/env/dependency contract.
cc_test(
    name = "batch_stream_processor_test_native_a10",
    srcs = glob([
        "NormalBatchStreamProcessorTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/models:models",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {'test.gpu':'A10'},
    tags = ["A10"],
)

# Original Native A10 compatibility declaration; unchanged fixture/data/env/dependency contract.
cc_test(
    name = "engine_test_native_a10",
    srcs = glob([
        "EngineTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps =  [
        ":mock_engine_native_a10",
    ] + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {'test.gpu':'A10'},
    tags = ["A10"],
)

# Original Native A10 compatibility declaration; unchanged fixture/data/env/dependency contract.
cc_test(
    name = "async_runner_test_native_a10",
    srcs = [
        "AsyncRunnerTest.cc",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {'test.gpu':'A10'},
    tags = ["A10"],
)
