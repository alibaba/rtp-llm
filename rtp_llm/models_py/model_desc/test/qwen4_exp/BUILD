load("//rtp_llm/models_py/test:defs.bzl", "models_py_test")

package(default_visibility = ["//visibility:public"])

_FIXTURE_DEPS = [
    ":fixtures",
    ":qsa_fixtures",
]

py_library(
    name = "fixtures",
    srcs = ["fixtures.py"] + ["ple_page_reference.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:models",
    ],
)

py_library(
    name = "qsa_fixtures",
    srcs = ["qsa_fixtures.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm:testlib",
        "//rtp_llm/models_py:models",
    ],
)

# Narrow deps on purpose: the replay entry validates cache metadata only, so
# this runs on a CPU host without the native engine runfiles.
py_test(
    name = "draft_host_prefix_test",
    srcs = ["draft_host_prefix_test.py"],
    main = "draft_host_prefix_test.py",
    deps = ["//rtp_llm/models_py:qsa_draft_replay_contract"],
)

models_py_test(
    name = "mtp_test",
    src = "mtp_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "ple_cache_test",
    src = "ple_cache_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "ple_graph_test",
    src = "ple_graph_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "ple_graph_test_sm120",
    src = "ple_graph_test.py",
    gpu = "RTX_5000_PRO_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "ple_host_test",
    src = "ple_host_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "ple_prefetch_test",
    src = "ple_prefetch_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "qsa_cache_test",
    src = "qsa_cache_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "qsa_graph_test",
    src = "qsa_graph_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "qsa_mtp_test",
    src = "qsa_mtp_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "qsa_mtp_sm120_test",
    src = "qsa_mtp_test.py",
    gpu = "RTX_5000_PRO_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "qsa_wiring_test",
    src = "qsa_wiring_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

models_py_test(
    name = "wiring_test",
    src = "wiring_test.py",
    gpu = "L20_CU13",
    deps = _FIXTURE_DEPS,
)

test_suite(
    name = "qwen4_runtime",
    tests = [
        ":draft_host_prefix_test",
        ":mtp_test",
        ":ple_cache_test",
        ":ple_graph_test",
        ":ple_host_test",
        ":ple_prefetch_test",
        ":qsa_cache_test",
        ":qsa_graph_test",
        ":qsa_mtp_test",
        ":qsa_wiring_test",
        ":wiring_test",
    ],
)
