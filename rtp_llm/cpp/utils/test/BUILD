load("//:def.bzl", "copts", "sm8x_test_exec_properties")
load("@rtp_llm//bazel:defs.bzl", "torch_deps")

test_copts = [
    "-fno-access-control",
] + copts()

google_test_deps = [
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
]

test_deps = [
    "//rtp_llm/cpp/utils:core_utils",
    "//rtp_llm/cpp/utils:kv_cache_utils",
    "//rtp_llm/cpp/models:dfa_utils",
    "@havenask//aios/autil:json",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
]

cc_test(
    name = "block_ref_counter_test",
    linkstatic = True,
    srcs = ["BlockRefCounterTest.cc"],
    copts = test_copts,
    deps = google_test_deps + [
        "//rtp_llm/cpp/cache:block_ref_counter",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_test(
    name = "lru_cache_test",
    srcs = [
        "LRUCacheTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + ["//rtp_llm/cpp/utils:lru_cache"],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = sm8x_test_exec_properties(),

)

cc_test(
    name = "dfa_util_test",
    srcs = [
        "DFAUtilTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = sm8x_test_exec_properties(),
)

cc_test(
    name = "prefix_to_candidate_tokens_test",
    srcs = [
        "PrefixToCandidateTokensTest.cc",
    ],
    data = [
        "gir_prefix_dict.json"
    ],
    copts = test_copts,
    deps = test_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = sm8x_test_exec_properties(),
)

cc_test(
    name = "linear_blocks_utils_test",
    srcs = [
        "LinearBlocksUtilsTest.cc",
    ],
    data = [],
    deps = google_test_deps + ["//rtp_llm/cpp/utils:linear_blocks_util"],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = sm8x_test_exec_properties(),
)

cc_test(
    name = "device_pin_test",
    srcs = [
        "DevicePinTest.cc",
    ],
    copts = copts(),
    deps = google_test_deps + ["//rtp_llm/cpp/utils:device_pin"],
    env = {
        "GPU_COUNT": "1",
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = sm8x_test_exec_properties(gpu_count = 1),
)

cc_test(
    name = "torch_cuda_oom_test",
    srcs = ["TorchCudaOomTest.cc"],
    copts = copts(),
    deps = google_test_deps + ["//rtp_llm/cpp/utils:torch_cuda_oom"],
)

cc_test(
    name = "torch_cuda_oom_diagnostics_test",
    srcs = ["TorchCudaOomDiagnosticsTest.cc"],
    copts = copts(),
    deps = google_test_deps + ["//rtp_llm/cpp/utils:torch_cuda_oom"],
    timeout = "short",
)

cc_test(
    name = "access_logger_test",
    srcs = ["AccessLoggerTest.cc"],
    deps = google_test_deps + ["//rtp_llm/cpp/utils:core_utils"],
    copts = copts(),
)
