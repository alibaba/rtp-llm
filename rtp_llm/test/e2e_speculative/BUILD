load("//:def.bzl", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

package(default_visibility = ["//visibility:public"])

test_copts = [
    "-fno-access-control",
] + copts()

cc_import(
    name = "cuda13_torch_nvshmem",
    shared_library = "@pip_gpu_cuda13_torch_torch//:site-packages/torch/lib/libtorch_nvshmem.so",
)

cuda13_torch_link_deps = select({
    "@//:using_cuda13_x86": [
        ":cuda13_torch_nvshmem",
    ],
    "//conditions:default": [],
})

cc_library(
    name = "e2e_speculative_harness_lib",
    srcs = ["e2e_speculative_harness.cc"],
    alwayslink = True,
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base:weights_converter",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/engine_base/stream:generate_config",
        "//rtp_llm/cpp/engine_base/stream:generate_types",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings:op_defs",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
    ] + select({
        "@//:using_cuda": [
            "@local_config_cuda//cuda:cuda_headers",
            "@local_config_cuda//cuda:cudart",
        ],
        "//conditions:default": [],
    }) + torch_deps() + cuda13_torch_link_deps,
)

cc_binary(
    name = "th_e2e_speculative_harness",
    srcs = ["//:rtp_compute_ops"],
    additional_linker_inputs = ["//:rtp_compute_ops"],
    linkopts = [
        "-Wl,-rpath='$$ORIGIN'",
        "-Wl,-rpath='$$ORIGIN/../../..'",
        "-Wl,--no-as-needed",
        "-lrtp_compute_ops",
        "-Wl,--as-needed",
    ],
    linkshared = 1,
    deps = [":e2e_speculative_harness_lib"],
)

# Pure CPU contract and architectural hygiene tests:
# - NO exec_properties, NO GPU tags, env GPU_COUNT="0"
# - Never imports rtp_llm.ops.compute_ops or CUDA .so files
py_library(
    name = "e2e_synth_checkpoints_py",
    srcs = ["synth_checkpoints.py"],
    deps = [
        "//rtp_llm:safetensors",
        "//rtp_llm:torch",
    ],
)

py_test(
    name = "e2e_spec_cpu_contracts_test",
    srcs = ["test_cpu_contracts_and_hygiene.py"],
    main = "test_cpu_contracts_and_hygiene.py",
    data = glob([
        "*.py",
        "*.cc",
    ]),
    env = {"GPU_COUNT": "0"},
    deps = [
        ":e2e_synth_checkpoints_py",
        "//rtp_llm:config",
        "//rtp_llm:safetensors",
        "//rtp_llm:testlib_lite",
        "//rtp_llm:torch",
    ],
)

py_library(
    name = "e2e_spec_harness_py",
    srcs = [
        "__init__.py",
        "e2e_harness.py",
    ],
    data = [
        ":th_e2e_speculative_harness",
        "//rtp_llm/models_py:ppu_sources",
    ],
    deps = [
        ":e2e_synth_checkpoints_py",
        "//rtp_llm:async_model",
        "//rtp_llm:config",
        "//rtp_llm:models",
        "//rtp_llm:safetensors",
        "//rtp_llm:sdk",
        "//rtp_llm:testlib",
        "//rtp_llm:torch",
        "//rtp_llm/models_py:models",
        "//rtp_llm/models_py:modules",
    ],
)

_L20_GPU_PROPS = {
    "gpu": "L20_CU13",
    "gpu_count": "1",
}

_L20_GPU_ENV = {
    "TEST_USING_DEVICE": "CUDA",
    "GPU_COUNT": "1",
}

py_test(
    name = "e2e_spec_tier1_lifecycle_test",
    srcs = ["test_tier1_lifecycle_and_sampling.py"],
    main = "test_tier1_lifecycle_and_sampling.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [":e2e_spec_harness_py"],
)

py_test(
    name = "e2e_spec_tier1_multimodal_test",
    srcs = ["test_tier1_multimodal_shift.py"],
    main = "test_tier1_multimodal_shift.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [":e2e_spec_harness_py"],
)

py_test(
    name = "e2e_spec_tier1_parity_test",
    srcs = ["test_tier1_executor_parity.py"],
    main = "test_tier1_executor_parity.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [":e2e_spec_harness_py"],
)

py_test(
    name = "e2e_spec_tier1_preexisting_models_test",
    srcs = ["test_tier1_preexisting_models.py"],
    main = "test_tier1_preexisting_models.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [":e2e_spec_harness_py"],
)

py_test(
    name = "e2e_spec_tier2_boundary_test",
    srcs = ["test_tier2_boundaries.py"],
    main = "test_tier2_boundaries.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [":e2e_spec_harness_py"],
)

py_test(
    name = "e2e_spec_tier3_pairwise_test",
    srcs = ["test_tier3_pairwise.py"],
    main = "test_tier3_pairwise.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [":e2e_spec_harness_py"],
)

py_library(
    name = "resident_weights_dev_helper_py",
    srcs = ["resident_weights_dev_helper.py"],
    deps = [
        "//rtp_llm:config",
        "//rtp_llm/resident_weights",
    ],
)

py_test(
    name = "e2e_spec_tier4_scenarios_test",
    srcs = ["test_tier4_scenarios.py"],
    main = "test_tier4_scenarios.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [":e2e_spec_harness_py"],
)

py_test(
    name = "e2e_spec_tier5_adversarial_test",
    srcs = ["test_tier5_adversarial.py"],
    main = "test_tier5_adversarial.py",
    data = [":th_e2e_speculative_harness"],
    env = _L20_GPU_ENV,
    exec_properties = _L20_GPU_PROPS,
    tags = ["L20_CU13"],
    deps = [
        ":e2e_spec_harness_py",
        ":resident_weights_dev_helper_py",
        "//rtp_llm/resident_weights",
    ],
)

test_suite(
    name = "e2e_speculative_cpu",
    tests = [
        ":e2e_spec_cpu_contracts_test",
    ],
)

test_suite(
    name = "e2e_speculative_gpu",
    tests = [
        ":e2e_spec_tier1_lifecycle_test",
        ":e2e_spec_tier1_multimodal_test",
        ":e2e_spec_tier1_parity_test",
        ":e2e_spec_tier1_preexisting_models_test",
        ":e2e_spec_tier2_boundary_test",
        ":e2e_spec_tier3_pairwise_test",
        ":e2e_spec_tier4_scenarios_test",
        ":e2e_spec_tier5_adversarial_test",
    ],
)

test_suite(
    name = "e2e_speculative_all",
    tests = [
        ":e2e_speculative_cpu",
        ":e2e_speculative_gpu",
    ],
)
