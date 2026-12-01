load("//:def.bzl", "copts")

cc_library(
    name = "cp_storage_geometry",
    hdrs = ["CpStorageGeometry.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/cache:cache_group_type",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_library(
    name = "cp_transfer_page",
    srcs = ["CpTransferPage.cc"],
    hdrs = ["CpTransferPage.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = ["//rtp_llm/cpp/cache:cache_group_type"],
)

cc_library(
    name = "cp_cache_store_plan",
    hdrs = ["CpCacheStorePlan.h"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/cache:cache_group_type",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)

cc_library(
    name = "cp_manager",
    srcs = ["CpManager.cc"],
    hdrs = ["CpManager.h"],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        ":cp_cache_store_plan",
        "//rtp_llm/cpp/cache:cache_config",
        "//rtp_llm/cpp/cache:cache_group_type",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/utils:core_utils",
    ],
)
