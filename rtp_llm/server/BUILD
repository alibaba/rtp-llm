package(default_visibility = ["//rtp_llm:__subpackages__"])

exports_files(
    [
        "server_args/server_args.py",
    ],
    visibility = ["//rtp_llm/tpu:__subpackages__"],
)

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
        "//rtp_llm/cpp/model_rpc/proto:flexlb_schedule_service_py_proto",
    ]
)
