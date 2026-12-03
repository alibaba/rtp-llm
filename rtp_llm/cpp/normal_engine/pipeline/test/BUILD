load("//:def.bzl", "cc_test_wrapper", "copts")
load("@arch_config//:arch_select.bzl", "torch_deps")

cc_test = cc_test_wrapper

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

cc_test(
    name = "pp_serialization_test",
    srcs = ["PPSerializationTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "pp_batch_stream_processor_test",
    srcs = ["PPBatchStreamProcessorTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/engine_base/grammar:xgrammar_tokenizer_info",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "pp_executor_test",
    srcs = ["PPExecutorTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/engine_base/grammar:xgrammar_tokenizer_info",
        "//rtp_llm/cpp/engine_base/schedulers:schedulers",
        "//rtp_llm/cpp/testing:device_test_utils",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/normal_engine/test:mock_engine",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_cuda//cuda:cudart",
    ] + torch_deps() + cuda13_torch_link_deps,
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "H20_CU13"},
    tags = ["H20_CU13"],
)

cc_test(
    name = "pp_cpu_smoke_test",
    srcs = ["PPCpuSmokeTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache:cache_core",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/engine_base:engine_base",
        "//rtp_llm/cpp/models:logits_processor",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/normal_engine:normal_engine",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/cpp/utils:device_tensor_utils",
        "//rtp_llm/cpp/utils:error_code",
        "//rtp_llm/models_py/bindings/core:exec_ops_hdr",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + select({
        "@//:using_cpu": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_cpu_stubs",
            "//rtp_llm/models_py/bindings/core:exec_ops_cache_store",
            "//rtp_llm/models_py/bindings/core:generic_sampler_fallback",
        ],
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        ],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
            "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
        ],
    }) + torch_deps() + cuda13_torch_link_deps,
    exec_properties = select({
        "@//:using_cpu": {},
        "@//:using_rocm": {"gpu": "MI308X-ROCM7"},
        "//conditions:default": {"gpu": "L20_CU13"},
    }),
)
