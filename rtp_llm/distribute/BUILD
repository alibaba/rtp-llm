package(default_visibility = ["//rtp_llm:__subpackages__"])

py_library(
    name = "distribute",
    srcs = glob(["*.py"]),
    deps = [
        "//rtp_llm:cuda_capability",
        "//rtp_llm:mega_moe",
        "//rtp_llm:moe_strategy_constants",
        "//rtp_llm/models_py/distributed:rank_layout",
    ],
)
