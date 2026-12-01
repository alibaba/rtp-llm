load("//:def.bzl", "copts")

test_copts = [
    "-fno-access-control",
] + copts()

cc_library(
    name = "mock_allocator_lib",
    hdrs = [
        "MockCoordinatorCacheManager.h",
    ],
    deps = [
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/distribute/context_parallel:cp_manager",
    ],
    copts = test_copts,
    visibility = ["//visibility:public"],
)