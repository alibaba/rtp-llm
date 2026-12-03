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
    ] + torch_deps(),
    # CPU-only logic, but normal_engine links libtorch_cuda, so the loader needs a
    # CUDA host. Any generic CUDA worker suffices (pinned L20_CU13) — no H20.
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

cc_test(
    name = "mtp_executor_test",
    testonly = True,
    srcs = glob([
        "MtpExecutorTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/utils:decode_publication_test_support",
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/normal_engine/test:mock_engine",
        "//rtp_llm/cpp/testing:device_test_utils",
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

cc_test(
    name = "mtp_main_thread_wait_test",
    testonly = True,
    args = ["--gtest_filter=MtpExecutorTest.testMainThreadWait*"],
    srcs = glob([
        "MtpExecutorTest.cc",
    ]),
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/utils:decode_publication_test_support",
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base/schedulers",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/cpp/normal_engine/test:mock_engine",
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
        "RTP_LLM_STREAM_ASYNC": "1",
        "RTP_LLM_DROP_BROAD_SYNC": "1",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

# Run the same executor regression with V4.1's published GPU state and asynchronous metadata preparation.
sh_test(
    name = "mtp_ngram_device_async_test",
    srcs = ["//:cc_test_wrapper.sh"],
    args = [
        "$(location :mtp_main_thread_wait_test_bin)",
        "--gtest_filter=MtpExecutorTest.testMainThreadWaitDSparkNgramTwoReorderedRounds",
    ],
    data = [":mtp_main_thread_wait_test_bin"],
    env = {
        "TEST_USING_DEVICE": "CUDA",
        "RTP_LLM_STREAM_ASYNC": "1",
        "RTP_LLM_DROP_BROAD_SYNC": "1",
        "RTP_LLM_DEVICE_INPUT": "1",
        "RTP_LLM_MTP_ASYNC_PREPARE": "1",
        "RTP_LLM_MTP_ASYNC_DEVICE_STATE": "1",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

# Sampling-phase timings + correctness fingerprints for the MTP + DSpARK
# decode path (draft / target / rejection sampling). Prints one line of
# SAMPLING_PHASE_BENCH JSON and never fails on latency unless
# SAMPLING_BENCH_MAX_DRAFT_US / SAMPLING_BENCH_MAX_TARGET_US gate it.
cc_test(
    name = "sampling_phase_bench_test",
    srcs = ["SamplingPhaseBenchTest.cc"],
    data = [],
    copts = test_copts,
    deps = [
        "//rtp_llm/models_py/bindings/core:sampling_params_hdr",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        # Production sampling op chain: execSampleGreedy / execRejectionSampling.
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        # invokeBatchApplyTemperaturePenalty<float>: temperature kernel alone.
        "//rtp_llm/models_py/bindings/common/kernels:kernels_sampling",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps(),
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "mtp_packed_sampling_test",
    srcs = ["MtpPackedSamplingTest.cc"],
    copts = copts(),
    deps = [
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/normal_engine",
        "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
        "//rtp_llm/models_py/bindings/common/kernels:dspark_packed_sampling",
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
