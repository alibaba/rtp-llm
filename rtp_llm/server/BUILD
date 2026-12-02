package(default_visibility = ["//rtp_llm:__subpackages__"])

py_library(
    name = "request_headers",
    srcs = ["request_headers.py"],
)

py_library(
    name = "server",
    srcs = glob([
        "*.py",
        "server_args/*.py"
    ], exclude = [
        "request_headers.py",
    ]),
    deps = [
        ":request_headers",
        "//rtp_llm:telemetry",
        "//rtp_llm:warmup",
        "//rtp_llm:vipserver",
        "//rtp_llm/cpp/cache/block_tree_cache/integration/rtp_llm:btc_args",
        "//rtp_llm/cpp/model_rpc/proto:flexlb_schedule_service_py_proto",
    ]
)
