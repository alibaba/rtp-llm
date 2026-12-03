load("@internal_impls//:impls.bzl", "TPU_TEST_EXEC_PROPERTIES")
load("@pip_dsv4_test//:requirements.bzl", test_requirement = "requirement")
load(
    "//rtp_llm/tpu/tests/worker:BUILD.bzl",
    "CPU_TEST_SRCS_GLOBS",
    "WORKER_TEST_DATA_GLOBS",
)

package(default_visibility = ["//visibility:public"])

_TPU_EXEC_PROPS_4GPU = dict(TPU_TEST_EXEC_PROPERTIES, gpu_count = "4") if TPU_TEST_EXEC_PROPERTIES else {}

exports_files(
    [
        "BUILD",
        "BUILD.bzl",
        "catalog.py",
        "lane_main.py",
        "test_fp8_kv_pool.py",
        "test_mxfp_moe.py",
        "test_nvfp4_pallas_device_node.py",
    ],
    visibility = ["//rtp_llm/tpu:__subpackages__"],
)

filegroup(
    name = "worker_test_data",
    srcs = glob(WORKER_TEST_DATA_GLOBS, allow_empty = True),
    tags = ["manual"],
)

# Unified CPU + CPU-JAX worker lane (Bazel-remote and local compatible via --config=tpu).
py_test(
    name = "worker_cpu_test",
    shard_count = 8,
    timeout = "long",
    srcs = ["lane_main.py"] + glob(CPU_TEST_SRCS_GLOBS),
    data = [
        ":worker_test_data",
        "//rtp_llm:utils/backend_registry.py",
        "//rtp_llm/tpu:engine_test_data",
        "//rtp_llm/tpu/tests:_lane_main.py",
        "BUILD",
        "BUILD.bzl",
    ],
    env = {
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    },
    legacy_create_init = 0,
    main = "lane_main.py",
    tags = [
        "cpu",
        "manual",
        "tpu-contract",
    ],
    deps = [test_requirement("pytest")],
)

py_test(
    name = "worker_glm53_cpu_test",
    timeout = "long",
    srcs = [
        "catalog.py",
        "lane_main.py",
        "test_glm53_pd_and_weights.py",
    ],
    args = ["--focus-file=test_glm53_pd_and_weights.py"],
    data = [
        ":worker_test_data",
        "//rtp_llm:utils/backend_registry.py",
        "//rtp_llm/tpu:engine_test_data",
        "//rtp_llm/tpu/tests:_lane_main.py",
    ],
    env = {
        "JAX_PLATFORMS": "cpu",
        "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
    },
    legacy_create_init = 0,
    main = "lane_main.py",
    tags = [
        "cpu",
        "manual",
        "tpu-contract",
    ],
    deps = [test_requirement("pytest")],
)

# Isolated per-file TPU device lane executing catalog.DEVICE_FILES.
py_test(
    name = "worker_device_remote_test",
    shard_count = 2,
    timeout = "long",
    srcs = [
        "catalog.py",
        "lane_main.py",
    ],
    args = ["--isolate-files"],
    data = [
        ":worker_test_data",
        "//rtp_llm/tpu:engine_test_data",
        "//rtp_llm/tpu/tests:_lane_main.py",
        "BUILD.bzl",
    ],
    exec_properties = _TPU_EXEC_PROPS_4GPU,
    env = {"RTP_TPU_NODE": "1"},
    legacy_create_init = 0,
    main = "lane_main.py",
    tags = ["manual", "exclusive-if-local"],
    deps = [test_requirement("pytest")],
)

_FP8_FOCUS_REMOTE_TESTS = [
    ("worker_fp8_kv_pool_remote_test", "test_fp8_kv_pool.py"),
    ("worker_mxfp_moe_remote_test", "test_mxfp_moe.py"),
    ("worker_nvfp4_moe_remote_test", "test_nvfp4_pallas_device_node.py"),
]

[
    py_test(
        name = target_name,
        timeout = "long",
        srcs = [
            "catalog.py",
            "lane_main.py",
            focus_src,
        ],
        args = ["--focus-file=" + focus_src],
        data = [
            ":worker_test_data",
            "//rtp_llm/tpu:engine_test_data",
            "//rtp_llm/tpu/tests:_lane_main.py",
        ],
        exec_properties = _TPU_EXEC_PROPS_4GPU,
        env = {"RTP_TPU_NODE": "1"},
        legacy_create_init = 0,
        main = "lane_main.py",
        tags = ["manual", "exclusive-if-local"],
        deps = [test_requirement("pytest")],
    )
    for target_name, focus_src in _FP8_FOCUS_REMOTE_TESTS
]
