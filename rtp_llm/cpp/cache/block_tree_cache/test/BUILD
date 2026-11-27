load("//:def.bzl", "cc_test_wrapper", "copts")
load("//bazel:arch_select.bzl", "no_block_copy_link_deps", "torch_deps")

cc_test = cc_test_wrapper

test_copts = [
    "-fno-access-control",
] + copts()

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
    "//rtp_llm/cpp/cache/block_tree_cache",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
] + cuda13_torch_link_deps + torch_deps() + no_block_copy_link_deps()

cc_test(
    name = "block_tree_reclaimer_test",
    testonly = True,
    exec_properties = {"gpu": "L20_CU13"},
    srcs = ["BlockTreeReclaimerTest.cc"],
    copts = test_copts,
    deps = test_deps + [
        ":completion_rpc_test_server",
        "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
        "//rtp_llm/cpp/model_rpc:broadcast_manager",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "@grpc//:grpc++",
    ],
    tags = ["L20_CU13"],
)

cc_test(
    name = "block_tree_task_pool_test",
    srcs = ["BlockTreeTaskPoolTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache/block_tree_cache:block_tree_task_pool",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

pool_test_copts = [
    "-fno-access-control",
] + copts()

pool_test_deps = [
    "//rtp_llm/cpp/cache:device_block_pool_config_helper",
    "//rtp_llm/cpp/cache/block_tree_cache",
    "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
    "//rtp_llm/cpp/cache/test:cache_config_test_utils",
    "//rtp_llm/cpp/config:config_modules",
    "//rtp_llm/cpp/config:model_config",
    "//rtp_llm/cpp/utils:core_utils",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
] + cuda13_torch_link_deps + torch_deps()

cc_test(
    name = "block_tree_cache_factory_test",
    exec_properties = {"gpu": "L20_CU13"},
    testonly = True,
    srcs = ["BlockTreeCacheFactoryTest.cc"],
    copts = pool_test_copts,
    tags = [
        "L20_CU13",
        "exclusive-if-local",
    ],
    deps = pool_test_deps + [
        ":block_tree_cache_test_utils",
        "//rtp_llm/cpp/cache/block_tree_cache:block_tree_cache_layout",
        "//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:rtp_storage_backend",
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/cache:coordinator_cache_manager",
        "//rtp_llm/cpp/cache/block_tree_cache/transfer/test:block_transfer_engine_test_utils",
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/models_py/bindings:crc_block_copy_hdr",
    ],
    env = {},
)

cc_test(
    name = "block_tree_test",
    exec_properties = {"gpu": "L20_CU13"},
    srcs = ["BlockTreeTest.cc"],
    copts = test_copts,
    deps = test_deps + [":block_tree_cache_test_utils"],
    env = {},
    tags = ["L20_CU13"],
)

test_suite(
    name = "block_tree_loader_test",
    tests = ["//rtp_llm/cpp/cache/block_tree_cache/load/test:block_tree_loader_test"],
)

cc_library(
    name = "completion_rpc_test_server",
    testonly = True,
    hdrs = ["CompletionRpcTestServer.h"],
    visibility = ["//rtp_llm/cpp/cache/block_tree_cache:__subpackages__"],
    deps = [
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_cc_proto",
        "@grpc//:grpc++",
    ],
)

cc_library(
    name = "bounded_thread_test_utils",
    testonly = True,
    hdrs = ["BoundedThreadTestUtils.h"],
    visibility = [
        "//rtp_llm/cpp/cache/block_tree_cache:__subpackages__",
        "//rtp_llm/cpp/engine_base/stream/test:__pkg__",
    ],
)

cc_library(
    name = "block_tree_cache_test_utils",
    srcs = ["BlockTreeCacheTestUtils.cc"],
    hdrs = [
        "BlockTreeCacheTestUtils.h",
    ],
    copts = test_copts,
    visibility = [
        "//rtp_llm/cpp/cache/block_tree_cache:__subpackages__",
        "//rtp_llm/cpp/cache/test:__pkg__",
        "//rtp_llm/cpp/engine_base/schedulers/test:__pkg__",
        "//rtp_llm/cpp/engine_base/stream/test:__pkg__",
        "//rtp_llm/cpp/engine_base/system_prompt/test:__pkg__",
    ],
    deps = [
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
        "//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:rtp_storage_backend",
        "//rtp_llm/cpp/cache/block_tree_cache/transfer/test:block_transfer_engine_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "@com_google_googletest//:gtest",
    ] + torch_deps(),
)

cc_test(
    name = "block_tree_cache_test",
    exec_properties = {"gpu": "L20_CU13"},
    testonly = True,
    srcs = ["BlockTreeCacheTest.cc"],
    copts = test_copts,
    tags = [
        "L20_CU13",
        "exclusive-if-local",
    ],
    deps = test_deps + [
        ":block_tree_cache_test_utils",
        "//rtp_llm/cpp/cache:cache_async_context",
    ],
    env = {},
)

cc_test(
    name = "block_tree_cache_integration_test",
    exec_properties = {"gpu": "L20_CU13"},
    testonly = True,
    srcs = ["BlockTreeCacheIntegrationTest.cc"],
    copts = test_copts,
    tags = [
        "L20_CU13",
        "exclusive-if-local",
    ],
    deps = test_deps + [":block_tree_cache_test_utils"],
    env = {},
)

cc_test(
    name = "device_full_cache_manager_test",
    srcs = [
        "DeviceFullCacheManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache/test:block_pool_test_helper",
    ],
    env = {},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "device_linear_cache_manager_test",
    srcs = [
        "DeviceLinearCacheManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache/test:block_pool_test_helper",
    ],
    env = {},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "device_swa_cache_manager_test",
    srcs = [
        "DeviceSWACacheManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache/test:block_pool_test_helper",
    ],
    env = {},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "device_swa_cache_manager_malloc_range_test",
    exec_properties = {"gpu": "L20_CU13"},
    srcs = [
        "DeviceSWACacheManagerMallocRangeTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_types",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {},
    tags = ["L20_CU13"],
)
