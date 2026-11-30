load("//:def.bzl", "copts")

cc_library(
    name = "schedulers",
    hdrs = glob([
        "*.h",
    ]),
    srcs = glob([
        "*.cc",
    ]),
    deps = [
        "//rtp_llm/cpp/distribute/context_parallel:cp_manager",
        "//rtp_llm/cpp/telemetry:telemetry",
        "//rtp_llm/cpp/engine_base/stream:stream",
        "//rtp_llm/cpp/engine_base/system_prompt:system_prompt",
        "//rtp_llm/cpp/cache:cache",
        "//rtp_llm/cpp/models:context_parallel_layout",
        "//rtp_llm/cpp/utils:profiling_scope",
    ],
    visibility = ["//visibility:public"],
)
