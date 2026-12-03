load("//:def.bzl", "cc_test_wrapper", "copts")
load("//bazel:arch_select.bzl", "no_block_copy_link_deps", "torch_deps")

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

test_deps = [
    "//rtp_llm/cpp/config:config_modules",
    "//rtp_llm/cpp/config:model_config",
    "//rtp_llm/cpp/cache",
    "//rtp_llm/cpp/utils:core_utils",
    ":cache_config_test_utils",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
] + select({
    "@//:using_rocm": [
        "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
    ],
    "//conditions:default": [
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
}) + torch_deps() + cuda13_torch_link_deps

cc_library(
    name = "mock_async_context",
    hdrs = ["MockAsyncContext.h"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_async_context",
        "@com_google_googletest//:gtest",
    ],
    visibility = ["//visibility:public"],
)

cc_test(
    name = "async_context_test",
    srcs = ["AsyncContextTest.cc"],
    copts = test_copts,
    deps = [
        ":mock_async_context",
        "//rtp_llm/cpp/cache:cache_async_context",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_library(
    name = "cache_config_test_utils",
    hdrs = [
        "CacheConfigTestUtils.h",
        "TestLayoutSpec.h",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:cache_types",
        "//rtp_llm/cpp/config:model_config",
    ],
    visibility = ["//visibility:public"],
)

cc_test(
    name = "cache_topology_test",
    srcs = ["CacheTopologyTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_config",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {},
)

cc_test(
    name = "pp_topology_validator_test",
    srcs = ["PPTopologyValidatorTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:kv_cache_specs",
        "//rtp_llm/cpp/cache:pp_topology_validator",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + select({
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        ],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
            "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        ],
    }) + cuda13_torch_link_deps,
    env = {},
    # The Torch/exec_ops link closure requires the CUDA driver at startup.
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "pp_stage_cache_config_test",
    srcs = ["PPStageCacheConfigTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/cache:kv_cache_specs",
        "//rtp_llm/cpp/cache:pp_topology_validator",
        "//rtp_llm/cpp/config:model_config",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + select({
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        ],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
            "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        ],
    }) + cuda13_torch_link_deps,
    env = {},
    # The Torch/exec_ops link closure requires the CUDA driver at startup.
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "cache_layer_layout_test",
    srcs = ["CacheLayerLayoutTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_types",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps(),
    env = {},
)

cc_test(
    name = "kv_cache_layout_view_test",
    srcs = ["KVCacheLayoutViewTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cp_slot_mapper",
        "//rtp_llm/cpp/cache:cache_types",
        "//rtp_llm/cpp/cache:kv_cache_specs",
        "//rtp_llm/models_py/bindings:op_defs",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps(),
    env = {},
)

cc_test(
    name = "cp_slot_mapper_test",
    srcs = [
        "CPSlotMapperTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cp_slot_mapper",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {},
)

cc_test(
    name = "kv_cache_resource_local_cache_keys_test",
    srcs = [
        "KVCacheResourceLocalCacheKeysTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {},
)

cc_library(
    name = "cache_config_creator_py_test_lib",
    srcs = ["CacheConfigCreatorPyTest.cc"],
    alwayslink = True,
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/pybind:py_utils",
        "//rtp_llm/cpp/pybind:th_compute_lib",
    ] + torch_deps(),
)

cc_binary(
    name = "cache_config_creator_py_test",
    linkshared = 1,
    visibility = ["//visibility:public"],
    deps = [":cache_config_creator_py_test_lib"],
)

cc_library(
    name = "block_pool_test_helper",
    hdrs = [
        "BlockPoolTestHelper.h",
    ],
    srcs = [
    ],
    copts = test_copts,
    deps = test_deps,
    alwayslink = 1,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "block_tree_cache_allocator_test_helper",
    visibility = ["//rtp_llm/cpp/cache:__subpackages__"],
    hdrs = [
        "BlockTreeCacheAllocatorTestHelper.h",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
    ],
)

cc_test(
    name = "block_pool_zero_init_test",
    srcs = ["BlockPoolZeroInitTest.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps(),
    tags = ["rocm"],
    exec_properties = {"gpu": "MI308X-ROCM7"},
)

cc_test(
    name = "block_pool_device_malloc_test",
    srcs = [
        "BlockPoolDeviceMallocTest.cc",
    ],
    copts = test_copts,
    deps = [
        ":cache_config_test_utils",
        "//rtp_llm/cpp/cache:device_block_pool_config_helper",
        "//rtp_llm/cpp/cache/block_tree_cache:device_block_pool",
        "//rtp_llm/cpp/disaggregate/cache_store:cache_store_interface",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + select({
        "@//:using_cuda": [
            "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
            "@local_config_cuda//cuda:cuda_headers",
            "@local_config_cuda//cuda:cudart",
        ],
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
            "@local_config_rocm//rocm:hip",
            "@local_config_rocm//rocm:rocm_headers",
        ],
        "//conditions:default": [],
    }),
    exec_properties = select({
        "@//:using_cuda": {
            "gpu": "H20_CU13",
            "gpu_count": "2",
        },
        "@//:using_rocm": {
            "gpu": "MI308X-ROCM7",
            "gpu_count": "2",
        },
        "//conditions:default": {},
    }),
    env = {
        "GPU_COUNT": "2",
    },
    tags = ["H20_CU13"],
)

cc_test(
    name = "memory_layout_strategy_test",
    srcs = [
        "MemoryLayoutStrategyTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps,
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "single_type_kv_cache_allocator_test",
    srcs = [
        "SingleTypeCoordinatorCacheManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        ":block_pool_test_helper",
        ":block_tree_cache_allocator_test_helper",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/test/mock:mock_allocator_lib",
    ],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "kv_cache_manager_test",
    srcs = [
        "KVCacheManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache/connector/p2p/test:mock_generate_stream",
        ":block_pool_test_helper",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
        "//rtp_llm/cpp/cache/events:kv_cache_event_publisher",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@rapidjson//:rapidjson",
    ],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "kv_cache_manager_with_tier_cache_test",
    srcs = [
        "KVCacheManagerWithTierCacheBasicTest.cc",
        "KVCacheManagerWithTierCacheCapacityTest.cc",
        "KVCacheManagerWithTierCacheComplexTopologyTest.cc",
        "KVCacheManagerWithTierCacheLoadFailureTest.cc",
        "KVCacheManagerWithTierCacheTestBase.cc",
        "KVCacheManagerWithTierCacheTestBase.h",
        "KVCacheManagerWithTierCacheWatermarkTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        ":block_pool_test_helper",
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/normal_engine",
    ],
    env = {},
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "kv_cache_manager_cp_test",
    srcs = [
        "KVCacheManagerCPSlotMapperTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        ":block_pool_test_helper",
    ],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "hybrid_kv_cache_allocator_test",
    srcs = [
        "HybridTypeCoordinatorCacheManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        ":block_pool_test_helper",
        ":block_tree_cache_allocator_test_helper",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
    ],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "hybrid_kv_cache_allocator_cp_shard_test",
    srcs = [
        "HybridCoordinatorCacheManagerCPShardTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        ":block_pool_test_helper",
        ":block_tree_cache_allocator_test_helper",
        "//rtp_llm/cpp/cache/block_tree_cache",
    ],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "hybrid_pool_kv_cache_allocator_test",
    srcs = [
        "HybridPoolCoordinatorCacheManagerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        ":block_pool_test_helper",
        ":block_tree_cache_allocator_test_helper",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
    ],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "dsv4_cache_test",
    srcs = [
        "DSV4CacheTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        ":block_pool_test_helper",
        ":block_tree_cache_allocator_test_helper",
        "//rtp_llm/cpp/cache:kv_cache_transfer_planner",
        "//rtp_llm/cpp/cache/block_tree_cache",
    ],
    env = {},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "kv_cache_resource_test",
    srcs = [
        "KVCacheResourceTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        ":cache_config_test_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {},
    # cache_config_test_utils -> cache_types -> torch_deps() keeps libtorch_cuda
    # in the link closure, so like its sibling tests this one needs a GPU node.
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "cache_group_publication_test",
    srcs = [
        "CacheGroupPublicationTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_group_type",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {},
)

cc_test(
    name = "coordinator_cache_manager_atomic_update_test",
    srcs = ["CoordinatorCacheManagerAtomicUpdateTest.cc"],
    copts = copts(),
    deps = [
        ":block_tree_cache_allocator_test_helper",
        ":cache_config_test_utils",
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        "//rtp_llm/cpp/cache:coordinator_cache_manager",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + select({
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        ],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
            "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        ],
    }) + cuda13_torch_link_deps,
    env = {
        "LOG_LEVEL": "ERROR",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "tp_cache_transfer_layout_test",
    srcs = ["TpCacheTransferLayoutTest.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/cache:tp_cache_transfer_layout",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "memory_and_linear_disk_cache_test",
    srcs = ["MemoryAndLinearDiskCacheTest.cc"],
    copts = test_copts,
    deps = [
        ":cache_config_test_utils",
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache:cache_capacity_negotiator",
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:coordinator_cache_manager",
        "//rtp_llm/cpp/cache/block_tree_cache",
        "//rtp_llm/cpp/cache/block_tree_cache:transfer_common",
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
        "//rtp_llm/cpp/cache/block_tree_cache/transfer/test:block_transfer_engine_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:device_tensor_utils",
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
    }) + torch_deps() + no_block_copy_link_deps() + cuda13_torch_link_deps,
    exec_properties = select({
        "@//:using_cpu": {},
        "@//:using_rocm": {"gpu": "MI308X-ROCM7"},
        "//conditions:default": {"gpu": "L20_CU13"},
    }),
)
