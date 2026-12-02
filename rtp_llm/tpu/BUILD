package(default_visibility = ["//visibility:public"])

exports_files([
    "_oss_io.py",
    "_spmd_parse.py",
    "protocol.py",
])

# TPU 树的两个非 test 聚合面均 manual（非 manual 会被
# //... 通配 build 展开——TPU 树按显式点名消费；先例 = 根 BUILD 各
# py_wheel 的 manual 标签形态）。
py_library(
    name = "engine",
    srcs = [
        "__init__.py",
        "_oss_io.py",
        "_spmd_parse.py",
        "mamba_budget.py",
        "protocol.py",
    ] + glob([
        "engine/**/*.py",
    ]),
    tags = ["manual"],
)

# Data only: the engine lane audits worker sources without importing its runtime.
filegroup(
    name = "engine_test_data",
    srcs = glob([
        "*.py",
        "engine/**/*.py",
        "worker/**/*.py",
    ]),
    tags = ["manual"],
)
