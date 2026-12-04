package(default_visibility = ["//visibility:public"])
load("@arch_config//:arch_select.bzl", "requirement")

requirement([
    "filelock",
    "numpy",
    "psutil",
    "requests",
    "torch",
])

py_library(
    name = "test_util",
    srcs = [
        "bench_util.py",
        "numeric_util.py",
        "cuda_graph_util.py",
        "port_util.py",
        "stream_util.py",
        "diff_util.py",
        "coredump_util.py",
    ],
    deps = [
        ":numpy",
        ":torch",
    ],
)

py_library(
    name = "coredump_util",
    srcs = ["coredump_util.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "jit_sys_path_setup",
    srcs = ["jit_sys_path_setup.py"],
    deps = [":filelock", "//rtp_llm:jit_cache_env"],
)

py_binary(
    name = "gpu_lock",
    deps = [":jit_sys_path_setup", ":filelock", ":numpy", ":torch"],
    main = "device_resource.py",
    srcs = ["device_resource.py", "jit_sys_path_setup.py"],
)

py_library(
    name = "device_resource",
    deps = [":filelock", ":jit_sys_path_setup"],
    srcs = ["device_resource.py"],
)

py_library(
    name = "hang_watchdog",
    srcs = ["hang_watchdog.py"],
)

py_library(
    name = "maga_server_manager",
    srcs = ["maga_server_manager.py"],
    deps = [
        ":psutil",
        ":requests",
        ":test_util",
        "//rtp_llm:config",
        "//rtp_llm:jit_cache_env",
    ],
    visibility = ["//visibility:public"],
)

py_test(
    name = "port_util_test",
    srcs = ["port_util_test.py"],
    deps = [
        ":test_util",
    ],
)

py_test(
    name = "maga_server_manager_test",
    srcs = ["maga_server_manager_test.py"],
    deps = [
        ":maga_server_manager",
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "numeric_util_test",
    srcs = ["numeric_util_test.py"],
    deps = [
        ":test_util",
        ":torch",
    ],
)


py_test(
    name = "device_resource_test",
    srcs = ["device_resource_test.py"],
    env = {"GPU_COUNT": "0"},
    deps = [":device_resource"],
)

py_test(
    name = "gpu_health_probe",
    srcs = ["gpu_health_probe.py"],
    main = "gpu_health_probe.py",
    deps = [":torch"],
    tags = ["SM100_ARM_CU13"],
    env = {"GPU_COUNT": "1"},
    exec_properties = {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
)

py_test(
    name = "jit_sys_path_setup_test",
    srcs = ["jit_sys_path_setup_test.py"],
    deps = [":jit_sys_path_setup", ":filelock"],
)
