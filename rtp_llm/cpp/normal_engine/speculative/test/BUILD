load("//:def.bzl", "cc_test_wrapper", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")
load("@rules_python//python:defs.bzl", "py_test")

cc_test = cc_test_wrapper

test_copts = [
    "-fno-access-control",
] + copts()

cc_test(
    name = "dspark_sample_seed_test",
    srcs = ["DSparkSampleSeedTest.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/normal_engine:dspark_sample_seed",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "GPU_COUNT": "0",
    },
    tags = ["cpu"],
)

cc_test(
    name = "dspark_adaptive_budget_test",
    srcs = ["DSparkAdaptiveBudgetTest.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/normal_engine:dspark_adaptive_budget",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "GPU_COUNT": "0",
    },
    tags = ["cpu"],
)

py_test(
    name = "dspark_bounded_distribution_test",
    srcs = ["dspark_bounded_distribution_test.py"],
    env = {
        "CUDA_VISIBLE_DEVICES": "",
        "GPU_COUNT": "0",
    },
    # Pure standard-library enumeration; it does not initialize an accelerator.
    tags = ["cpu"],
)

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

# Keep the speculative lifecycle and sampler tests runnable on both GPU stacks.
_spec_gpu_deps = select({
    "@//:using_rocm": [
        "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        "@local_config_rocm//rocm:rocm_headers",
        "@local_config_rocm//rocm:rocm",
    ],
    "//conditions:default": [
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ],
})

cc_test(
    name = "speculative_sampler_test",
    srcs = [
        "SpeculativeSamplerTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/normal_engine",
        # FastTopKSampler::forward calls execMappingDraft2Target (draft-to-target
        # vocab mapping); pair exec_ops_test_lib with cuda_impl like models/test.
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps() + cuda13_torch_link_deps,
    # Includes CUDA point-mass rejection sampling and force-accept coverage.
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "mtp_batch_stream_processor_test",
    srcs = glob([
        "MtpBatchStreamProcessorTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _spec_gpu_deps + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "mtp_compute_test",
    srcs = glob([
        "MtpComputeTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/models:logits_processor",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

mtp_executor_test_deps = [
    "//rtp_llm/cpp/cache",
    "//rtp_llm/cpp/cache/test:cache_config_test_utils",
    "//rtp_llm/cpp/config:config_modules",
    "//rtp_llm/cpp/distribute:cpu_tp_broadcaster",
    "//rtp_llm/cpp/engine_base/schedulers",
    "//rtp_llm/cpp/models",
    "//rtp_llm/cpp/normal_engine",
    "//rtp_llm/cpp/normal_engine/test:mock_engine",
    "//rtp_llm/cpp/testing:device_test_utils",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
] + _spec_gpu_deps + torch_deps() + cuda13_torch_link_deps

cc_test(
    name = "mtp_executor_test",
    srcs = glob([
        "MtpExecutorTest.cc",
    ]),
    visibility = ["//visibility:public"],
    args = select({
        "@//:using_ppu": ["--gtest_filter=MtpExecutorTest.testMultiBatchDecode"],
        "//conditions:default": [],
    }),
    data = [],
    copts = test_copts,
    deps = mtp_executor_test_deps,
    env = select({
        "@//:using_ppu": {
            "TEST_USING_DEVICE": "CUDA",
            "RTP_LLM_STREAM_ASYNC": "0",
            "RTP_LLM_MTP_ASYNC_DEVICE_STATE": "0",
        },
        "//conditions:default": {"TEST_USING_DEVICE": "CUDA"},
    }),
    exec_properties = select({
        "@//:using_ppu": {"gpu": "PPU-ZW810E"},
        "//conditions:default": {"gpu": "L20_CU13"},
    }),
    tags = ["L20_CU13", "PPU-ZW810E"],
)

cc_test(
    name = "mtp_linear_replay_async_test",
    srcs = ["MtpExecutorTest.cc"],
    copts = test_copts,
    deps = mtp_executor_test_deps,
    args = ["--gtest_filter=MtpExecutorTest.LinearReplay*"],
    env = {
        "TEST_USING_DEVICE": "CUDA",
        "RTP_LLM_STREAM_ASYNC": "1",
        "RTP_LLM_DEVICE_INPUT": "1",
        "RTP_LLM_DROP_BROAD_SYNC": "1",
        "RTP_LLM_MTP_ASYNC_PREPARE": "1",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "mtp_main_thread_wait_test",
    testonly = True,
    args = ["--gtest_filter=MtpExecutorTest.testMainThreadWait*"],
    srcs = glob([
        "MtpExecutorTest.cc",
    ]),
    visibility = ["//visibility:public"],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/distribute:cpu_tp_broadcaster",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/normal_engine/test:mock_engine",
        "//rtp_llm/cpp/testing:device_test_utils",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + _spec_gpu_deps + torch_deps() + cuda13_torch_link_deps,
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "mtp_multi_step_draft_graph_test",
    srcs = [
        "MtpMultiStepDraftGraphTest.cc",
    ],
    data = [
        "//:rtp_compute_ops",
        "//rtp_llm:device",
        "//rtp_llm/models_py:modules",
        "//rtp_llm/models_py/distributed:distributed_argmax",
        "//rtp_llm/models_py/distributed:rank_layout",
    ],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/normal_engine/test:mock_engine",
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/models_py/bindings:op_defs",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/models_py/bindings/cuda/kernels:mtp_target_verify_prepare",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)
