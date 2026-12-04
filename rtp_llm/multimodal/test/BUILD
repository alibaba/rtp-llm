load("@arch_config//:arch_select.bzl", "telemetry_test_deps")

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
    name = "glm54_vit_test",
    srcs = ["glm54_vit_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "glm54_mock_vit_test",
    srcs = ["glm54_mock_vit_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "mm_feature_hash_batch_test",
    srcs = ["mm_feature_hash_batch_test.py"],
    data = ["//:th_transformer"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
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
    name = "preprocess_ipc_test",
    srcs = ["preprocess_ipc_test.py"],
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

py_test(
    name = "mm_embedding_cache_gpu_test",
    srcs = ["mm_embedding_cache_test.py"],
    main = "mm_embedding_cache_test.py",
    args = ["-v", "EmbeddingGpuCpuTest"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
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
    exec_properties = {"gpu": "A10_CU13"},
    tags = ["A10_CU13"],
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
    exec_properties = {"gpu": "A10_CU13"},
    tags = ["A10_CU13"],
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
    tags = ["SM100_ARM_CU13"],
    exec_properties = {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
)

py_test(
    name = "deepseek_v41_vision_test",
    srcs = ["deepseek_v41_vision_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["SM100_ARM_CU13"],
    exec_properties = {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
)

py_test(
    name = "deepseek_vision_test",
    srcs = ["deepseek_vision_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["SM100_ARM_CU13"],
    exec_properties = {"gpu": "SM100_ARM_CU13", "gpu_count": "1"},
)


py_test(
    name = "shared_url_cache_test",
    srcs = ["shared_url_cache_test.py"],
    deps = ["//rtp_llm:testlib"],
    env = {"GPU_COUNT": "0", "CUDA_VISIBLE_DEVICES": ""},
)


py_test(
    name = "mm_media_tracing_test",
    srcs = ["mm_media_tracing_test.py"],
    deps = ["//rtp_llm:testlib"] + telemetry_test_deps(),
    env = {"GPU_COUNT": "0", "CUDA_VISIBLE_DEVICES": ""},
)


py_test(
    name = "source_download_executor_test",
    srcs = ["source_download_executor_test.py"],
    deps = ["//rtp_llm:multimodal"],
)


py_test(
    name = "mm_batch_pipeline_test",
    srcs = ["mm_batch_pipeline_test.py"],
    deps = ["//rtp_llm:testlib"],
    tags = ["manual"],
)


py_test(
    name = "mm_inspection_pipeline_test",
    srcs = ["mm_inspection_pipeline_test.py"],
    deps = [":remote_embedding_test_helpers", ":process_engine_test_helpers"],
    data = [":testdata"],
)


py_test(
    name = "mm_remote_embedding_engine_test",
    srcs = ["mm_remote_embedding_engine_test.py"],
    deps = [":remote_embedding_test_helpers", "//rtp_llm:testlib"],
)


py_test(
    name = "mm_kvcm_emb_client_integration_test",
    timeout = "long",
    srcs = [
        "mm_kvcm_emb_client_integration_test.py",
    ],
    tags = ["manual"],
    deps = [
        "//rtp_llm:testlib",
    ],
)


py_library(
    name = "remote_embedding_test_helpers",
    testonly = True,
    srcs = ["remote_embedding_test_helpers.py"],
    deps = ["//rtp_llm:testlib"],
)


py_test(
    name = "registered_object_transport_failure_test",
    srcs = ["registered_object_transport_test.py"],
    main = "registered_object_transport_test.py",
    deps = ["//rtp_llm:testlib"],
    env = {"CUDA_VISIBLE_DEVICES": "", "GPU_COUNT": "0"},
)

py_test(
    name = "mm_preprocess_executor_test",
    srcs = ["mm_preprocess_executor_test.py"],
    deps = ["//rtp_llm:testlib"],
)

py_test(
    name = "glm54_vit_batch_test",
    srcs = ["glm54_vit_batch_test.py", "glm54_vit_test.py"],
    main = "glm54_vit_batch_test.py",
    data = ["//:th_transformer"],
    deps = ["//rtp_llm:testlib"],
    exec_properties = {"gpu": "L20_CU13", "gpu_count": "1"},
    tags = ["L20_CU13"],
)
