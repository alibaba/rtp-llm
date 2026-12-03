load("//:def.bzl", "cc_test_wrapper", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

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

test_deps = [
    "//rtp_llm/cpp/testing:device_test_utils",
    "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
    "//rtp_llm/cpp/utils:core_utils",
    "//rtp_llm/cpp/normal_engine:normal_engine",
    "//rtp_llm/cpp/engine_base/schedulers:schedulers",
    "//rtp_llm/cpp/config:config_modules",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
    "@local_config_cuda//cuda:cuda_headers",
    "@local_config_cuda//cuda:cudart",
] + torch_deps() + cuda13_torch_link_deps

async_cache_test_deps = test_deps + [
    "//rtp_llm/cpp/cache/test:cache_config_test_utils",
    "//rtp_llm/cpp/cache/test/mock:mock_allocator_lib",
]

cc_test(
    name = "linear_replay_scheduler_regression_test",
    srcs = ["LinearReplaySchedulerRegressionTest.cc"],
    copts = copts() + ["-fno-access-control"],
    deps = test_deps + [
        "//rtp_llm/cpp/cache/block_tree_cache:block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
    ],
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "fifo_scheduler_test",
    srcs = [
        "FIFOSchedulerTest.cc",
    ],
    data = [],
    copts = copts() + ["-fno-access-control"],
    deps = test_deps + [
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/cache/test/mock:mock_allocator_lib",
        "//rtp_llm/cpp/cache/block_tree_cache:block_tree_cache",
    ],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "fifo_scheduler_async_cache_test",
    srcs = [
        "FIFOSchedulerAsyncCacheTest.cc",
    ],
    data = [],
    copts = copts() + ["-fno-access-control"],
    deps = async_cache_test_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "pp_scheduler_test",
    srcs = ["PPSchedulerTest.cc"],
    copts = copts() + ["-fno-access-control"],
    deps = async_cache_test_deps,
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "batch_decode_scheduler_stop_test",
    srcs = ["BatchDecodeSchedulerStopTest.cc"],
    copts = copts() + ["-fno-access-control"],
    deps = async_cache_test_deps,
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "fifo_scheduler_mixed_starvation_test",
    srcs = ["FIFOSchedulerMixedStarvationTest.cc"],
    copts = copts() + ["-fno-access-control"],
    deps = [
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/utils:core_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + select({
        "@//:using_cpu": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_cpu_stubs",
            "//rtp_llm/models_py/bindings/core:exec_ops_cache_store",
            "//rtp_llm/models_py/bindings/core:generic_sampler_fallback",
        ],
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        ],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
            "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        ],
    }) + torch_deps() + cuda13_torch_link_deps,
    env = select({
        "@//:using_cpu": {},
        "@//:using_rocm": {"TEST_USING_DEVICE": "ROCM"},
        "//conditions:default": {"TEST_USING_DEVICE": "CUDA"},
    }),
    exec_properties = select({
        "@//:using_cpu": {},
        "@//:using_rocm": {"gpu": "MI308X-ROCM7"},
        "//conditions:default": {"gpu": "L20_CU13"},
    }),
    tags = ["L20_CU13"],
)
