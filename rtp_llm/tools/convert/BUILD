package(default_visibility = ["//:__subpackages__"])

py_library(
    name = "convert",
    srcs = glob([
        "*.py",
    ]),
    deps = [
        "//rtp_llm:numpy",
        "//rtp_llm:safetensors",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "qwen3_dspark_convert_test",
    srcs = [
        "qwen3_dspark_convert.py",
        "qwen3_dspark_convert_test.py",
    ],
    deps = [
        "//rtp_llm:numpy",
        "//rtp_llm:safetensors",
        "//rtp_llm:torch",
    ],
)
