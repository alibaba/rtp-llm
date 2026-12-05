load("//rtp_llm/models_py:checkpoint_test_platforms.bzl", "checkpoint_reader_test_env")

filegroup(
    name = "testdata",
    srcs = glob([
        "testdata/*",
        "testdata/**",
    ]),
)

py_library(
    name = "mm_cache_test_store",
    srcs = ["mm_cache_test_store.py"],
    testonly = True,
)

py_test(
    name = "qwen4_multimodal_test",
    srcs = ["qwen4_multimodal_test.py"],
    deps = [
        ":mm_cache_test_store",
        "//rtp_llm:testlib",
        "//rtp_llm/models_py/model_desc/test/qwen4_exp:qsa_fixtures",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "multimodal_image_load_test",
    srcs = [
        "multimodal_image_load_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "multimodal_process_engine_test",
    srcs = [
        "multimodal_process_engine_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
    data = [
        ":testdata",
    ],
    env = {
        "MM_CACHE_ITEM_NUM": "0",
    },
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "multiprocess_preprocess_executor_test",
    srcs = ["multiprocess_preprocess_executor_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "multimodal_util_test",
    srcs = [
        "multimodal_util_test.py",
    ],
    deps = [
        "//rtp_llm:multimodal",
        "//rtp_llm:testlib_lite",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
    ],
    data = [
        ":testdata",
    ],
)

py_test(
    name = "mm_profiler_test",
    srcs = [
        "mm_profiler_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "vit_metrics_test",
    srcs = [
        "vit_metrics_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "qwen35_prefix_detection_test",
    srcs = [
        "qwen35_prefix_detection_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "mm_scheduler_test",
    srcs = [
        "mm_scheduler_test.py",
    ],
    env = {"GPU_COUNT": "0"},
    deps = [
        "//rtp_llm:testlib",
    ],
)

py_test(
    name = "mm_output_transport_test",
    srcs = [
        "mm_output_transport_test.py",
    ],
    deps = [
        "//rtp_llm:testlib",
    ],
)

# This target covers the production shared-library and Python/C++ config boundary.
# The real Barex multi-GPU export -> read -> release smoke lives in internal_source.
py_test(
    name = "mm_rdma_exporter_library_test",
    srcs = [
        "mm_rdma_exporter_library_test.py",
    ],
    data = [
        "//rtp_llm/libs:libmm_rdma_exporter_so",
        "//rtp_llm/libs:librtp_compute_ops_so",
        "//rtp_llm/libs:libth_transformer_config_so",
    ],
    deps = [
        "//rtp_llm:config_ops",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "mm_embedding_cache_test",
    srcs = ["mm_embedding_cache_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_library(
    name = "process_engine_test_helpers",
    testonly = True,
    srcs = ["multimodal_process_engine_test.py"],
    data = [":testdata"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "mm_remote_embedding_cache_test",
    srcs = ["mm_remote_embedding_cache_test.py"],
    deps = [
        ":mm_cache_test_store",
        ":process_engine_test_helpers",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "mm_kvcm_emb_client_test",
    srcs = ["mm_kvcm_emb_client_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "mm_kvcm_emb_config_test",
    srcs = ["mm_kvcm_emb_config_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "mm_kvcm_tensor_object_test",
    srcs = ["mm_kvcm_tensor_object_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "mm_cancellation_test",
    srcs = ["mm_cancellation_test.py"],
    deps = [":process_engine_test_helpers"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "cuda_graph_gate_test",
    srcs = ["cuda_graph_gate_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "qwen3_vl_embedding_test",
    srcs = ["qwen3_vl_embedding_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "deepseek_v41_processor_test",
    srcs = ["deepseek_v41_processor_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["open_skip"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "deepseek_v41_vision_test",
    srcs = ["deepseek_v41_vision_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["SM103_CU13", "open_skip"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)

py_test(
    name = "deepseek_v41_newloader_test",
    srcs = ["deepseek_v41_newloader_test.py"],
    env = checkpoint_reader_test_env(),
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:new_loader_core", "//rtp_llm:fastsafetensors"] + select({
        "@//:using_rocm": ["//rtp_llm:fast-safetensors"],
        "//conditions:default": [],
    }),
)

py_test(
    name = "deepseek_vision_test",
    srcs = ["deepseek_vision_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["SM103_CU13", "open_skip"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "1"},
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
)
