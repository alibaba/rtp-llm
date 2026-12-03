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

test_deps = [
    "//rtp_llm/cpp/testing:device_test_utils",
    "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
    "//rtp_llm/cpp/normal_engine:normal_engine",
    "//rtp_llm/cpp/models:models",
    "//rtp_llm/cpp/config:config_modules",
    "@com_google_googletest//:gtest",
    "@com_google_googletest//:gtest_main",
    "@local_config_cuda//cuda:cuda_headers",
    "@local_config_cuda//cuda:cudart",
] + torch_deps() + cuda13_torch_link_deps

cc_test(
    name = "model_data_test",
    srcs = [
        "ModelDataTest.cc",
    ],
    data = [],
    copts = test_copts,
    deps = test_deps + ["//rtp_llm/cpp/distribute:cpu_tp_broadcaster"],
    env = {
        "TEST_USING_DEVICE": "CUDA",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "model_inputs_logger_test",
    srcs = ["ModelInputsLoggerTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/models:model_inputs_logger",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ] + torch_deps(),
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

cc_test(
    name = "pywrapped_model_mixed_pd_test",
    srcs = ["PyWrappedModelMixedPdTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings:op_defs",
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
    tags = ["L20_CU13"],
)

cc_test(
    name = "pywrapped_model_device_sampling_test",
    srcs = ["PyWrappedModelDeviceSamplingTest.cc"],
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/cache/test:cache_config_test_utils",
        "//rtp_llm/cpp/config:config_modules",
        "//rtp_llm/cpp/models:models",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings:op_defs",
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
    tags = ["L20_CU13"],
)

py_test(
    name = "model_inputs_replay_test",
    srcs = ["model_inputs_replay_test.py"],
    tags = [
        "H20_CU13",
        "manual",
    ],
    deps = ["//rtp_llm/models_py/standalone:auto_model"],
    exec_properties = {"gpu": "H20_CU13"},
)

cc_library(
    name = "pywrapped_model_cache_store_integration_test_lib",
    srcs = ["PyWrappedModelCacheStoreIntegrationTest.cc"],
    alwayslink = True,
    copts = test_copts,
    deps = [
        "//rtp_llm/cpp/cache",
        "//rtp_llm/cpp/disaggregate/cache_store:cache_store_interface",
        "//rtp_llm/cpp/metrics:metrics",
        "//rtp_llm/cpp/engine_base:weights_converter",
        "//rtp_llm/cpp/models",
        "//rtp_llm/cpp/utils:core_utils",
        "//rtp_llm/models_py/bindings:op_defs",
        "//rtp_llm/models_py/bindings/common",
        "@havenask//aios/kmonitor:kmonitor_client_cpp",
    ] + select({
        "@//:using_rocm": [
            "//rtp_llm/models_py/bindings/core:exec_ctx_rocm",
        ],
        "//conditions:default": [
            "//rtp_llm/models_py/bindings/core:exec_ops_test_lib",
            "//rtp_llm/models_py/bindings/cuda/ops:cuda_impl",
            "//rtp_llm/models_py/bindings/cuda/ops:gpu_base",
        ],
    }) + torch_deps(),
)

cc_binary(
    name = "th_pywrapped_model_cache_store_integration_test",
    deps = [":pywrapped_model_cache_store_integration_test_lib"],
    linkshared = 1,
)

pywrapped_model_test_deps = [
    "//rtp_llm:config",
    "//rtp_llm:torch",
]

py_test(
    name = "native_lm_head_test",
    args = ["NativeLmHeadTest"],
    srcs = [
        "native_lm_head_test.py",
        "pywrapped_model_cache_store_integration_test.py",
    ],
    main = "native_lm_head_test.py",
    data = [":th_pywrapped_model_cache_store_integration_test"],
    deps = pywrapped_model_test_deps,
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "RTX_5000_PRO_CU13"},
    tags = ["RTX_5000_PRO_CU13"],
)

py_test(
    name = "native_lm_head_tp_test",
    srcs = [
        "native_lm_head_test.py",
        "pywrapped_model_cache_store_integration_test.py",
    ],
    main = "native_lm_head_test.py",
    args = ["NativeLmHeadTpTest"],
    data = [":th_pywrapped_model_cache_store_integration_test"],
    deps = pywrapped_model_test_deps,
    env = {"TEST_USING_DEVICE": "CUDA", "GPU_COUNT": "2"},
    exec_properties = {"gpu": "RTX_5000_PRO_CU13", "gpu_count": "2"},
    tags = ["RTX_5000_PRO_CU13"],
)

py_test(
    name = "pywrapped_model_cache_store_integration_test",
    srcs = ["pywrapped_model_cache_store_integration_test.py"],
    data = [":th_pywrapped_model_cache_store_integration_test"],
    deps = pywrapped_model_test_deps,
    env = {"TEST_USING_DEVICE": "CUDA"},
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "pywrapped_model_cache_store_integration_test_rocm",
    main = "pywrapped_model_cache_store_integration_test.py",
    srcs = ["pywrapped_model_cache_store_integration_test.py"],
    data = [":th_pywrapped_model_cache_store_integration_test"],
    deps = pywrapped_model_test_deps,
    env = {"TEST_USING_DEVICE": "ROCM"},
    tags = ["rocm"],
    exec_properties = {"gpu": "MI308X-ROCM7"},
)

py_test(
    name = "pywrapped_model_dirty_capture_test",
    main = "pywrapped_model_cache_store_integration_test.py",
    srcs = ["pywrapped_model_cache_store_integration_test.py"],
    args = [
        "PyWrappedModelCacheStoreIntegrationTest.test_dirty_generation_prefill_capture_does_not_retain_cache_manager",
    ],
    data = [":th_pywrapped_model_cache_store_integration_test"],
    deps = pywrapped_model_test_deps + [
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "ENABLE_CUDA_GRAPH_DEBUG_MODE": "1",
        "NOT_USE_DEFAULT_STREAM": "1",
        "RTP_LLM_RUN_PYWRAPPED_DIRTY_CAPTURE_TEST": "1",
        "TEST_USING_DEVICE": "CUDA",
    },
    tags = ["H20_CU13"],
    exec_properties = {"gpu": "H20_CU13"},
)

py_test(
    name = "pywrapped_model_dirty_capture_test_rocm",
    main = "pywrapped_model_cache_store_integration_test.py",
    srcs = ["pywrapped_model_cache_store_integration_test.py"],
    args = [
        "PyWrappedModelCacheStoreIntegrationTest.test_dirty_generation_prefill_capture_does_not_retain_cache_manager",
    ],
    data = [":th_pywrapped_model_cache_store_integration_test"],
    deps = pywrapped_model_test_deps + [
        "//rtp_llm/models_py:modules",
    ],
    env = {
        "ENABLE_CUDA_GRAPH_DEBUG_MODE": "1",
        "NOT_USE_DEFAULT_STREAM": "1",
        "RTP_LLM_RUN_PYWRAPPED_DIRTY_CAPTURE_TEST": "1",
        "TEST_USING_DEVICE": "ROCM",
    },
    tags = ["rocm"],
    exec_properties = {"gpu": "MI308X-ROCM7"},
)
