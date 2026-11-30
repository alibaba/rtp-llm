load("//:def.bzl", "copts")

cc_library(
    name = "connector_base",
    hdrs = [
        "Meta.h",
    ],
    copts = copts(),
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/cpp/cache:cache_async_context",
        "//rtp_llm/cpp/cache:batch_kv_cache_resource",
        "//rtp_llm/cpp/config:role_types",
        "//rtp_llm/cpp/utils:error_code",
    ],
)
