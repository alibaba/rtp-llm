package(default_visibility = ["//rtp_llm:__subpackages__"])

# Pure stdlib rank coordinates and port layout; zero torch/ops deps so both
# native startup paths and pure-Python RL clients share one source of truth.
py_library(
    name = "topology_primitives",
    srcs = [
        "rank_layout.py",
        "worker_info.py",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "distribute",
    srcs = glob(
        ["*.py"],
        exclude = [
            "rank_layout.py",
            "worker_info.py",
        ],
    ),
    deps = [
        ":topology_primitives",
        "//rtp_llm/models_py/distributed:rank_layout",
    ],
)
