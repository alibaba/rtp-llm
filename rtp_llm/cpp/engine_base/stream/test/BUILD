load("//:def.bzl", "cc_test_wrapper", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")
load("//bazel:device_defs.bzl", "device_impl_target")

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
    "//rtp_llm/cpp/normal_engine:normal_engine",
    "//rtp_llm/cpp/engine_base:engine_base",
    "//rtp_llm/cpp/engine_base/stream:stream",
    "//rtp_llm/cpp/testing:device_test_utils",
    "//rtp_llm/cpp/config:config_modules",
    "//rtp_llm/cpp/cache/test:cache_config_test_utils",
    "//rtp_llm/cpp/cache/test/mock:mock_allocator_lib",
    "//rtp_llm/cpp/cache/test:mock_async_context",
    "//rtp_llm/cpp/cache/block_tree_cache:block_tree_cache",
    "//rtp_llm/cpp/cache/connector/p2p:connector",
] + torch_deps() + device_impl_target() + cuda13_torch_link_deps

cc_test(
    name = "stream_cache_resource_test",
    testonly = True,
    srcs = [
        "StreamCacheResourceTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache/block_tree_cache/test:block_tree_cache_test_utils",
        "//rtp_llm/cpp/cache/block_tree_cache/test:bounded_thread_test_utils",
    ],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "generate_stream_test",
    srcs = [
        "GenerateStreamTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
        "RTP_LLM_STREAM_ASYNC": "0",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "generate_stream_state_test",
    srcs = [
        "GenerateStreamStateTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps,
    # Count the otherwise non-virtual pending-abort seam without changing the
    # production API. This is the Itanium ABI symbol for
    # rtp_llm::KVCacheManager::abortPendingLoad(shared_ptr<AsyncContext> const&).
    linkopts = [
        "-Wl,--wrap=_ZN7rtp_llm14KVCacheManager16abortPendingLoadERKSt10shared_ptrINS_12AsyncContextEE",
    ],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "pd_sep_kv_cache_release_test",
    srcs = [
        "PdSepKVCacheReleaseTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + [
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/connector/p2p/transfer:backend_factory",
        "//rtp_llm/cpp/cache/connector/p2p/plan:transfer_plan_glue",
        "//rtp_llm/cpp/cache/connector/p2p:layer_cache_buffer",
        "//rtp_llm/cpp/cache/connector/p2p:layer_block_converter",
        "//rtp_llm/cpp/disaggregate/cache_store",
        "//rtp_llm/cpp/model_rpc:model_rpc_server",
        "//rtp_llm/models_py/bindings/common",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "@havenask//aios/autil:base64",
        "@havenask//aios/autil:zlib",
    ],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "generate_stream_dp_tsan_test",
    srcs = [
        "GenerateStreamDpTsanTest.cc",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/utils:core_utils",
        "@havenask//aios/autil:env_util",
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

cc_test(
    name = "complete_token_ids_test",
    srcs = ["CompleteTokenIdsTest.cc"],
    copts = copts(),
    deps = ["//rtp_llm/cpp/engine_base/stream:complete_token_ids", "@com_google_googletest//:gtest", "@com_google_googletest//:gtest_main"] + torch_deps() + cuda13_torch_link_deps,
)
