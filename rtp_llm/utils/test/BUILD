load("@arch_config//:arch_select.bzl", "requirement")
load("//rtp_llm/test/smoke:defs.bzl", "custom_smoke_test")

requirement([
    "grpcio",
    "protobuf",
    "triton",
])

filegroup(
    name = "testdata",
    srcs = glob([
        "testdata/*",
        "testdata/**",
    ]),
    visibility = ["//visibility:public"],
)

py_test(
    name = "swizzle_utils_test",
    srcs = [
        "swizzle_utils_test.py",
    ],
    deps = [
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "torch_extension_lock_test",
    srcs = ["torch_extension_lock_test.py"],
    deps = ["//rtp_llm:torch_extension_lock"],
)

py_test(
    name = "jit_cache_env_test",
    srcs = ["jit_cache_env_test.py"],
    deps = ["//rtp_llm:jit_cache_env", "//rtp_llm/test/utils:jit_sys_path_setup"],
)

py_test(
    name = "jit_cache_compile_test",
    size = "large",
    srcs = ["jit_cache_compile_test.py"],
    deps = ["//rtp_llm:jit_cache_manager_lib", ":triton"],
    target_compatible_with = select({
        "@//:using_cuda13_x86": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    tags = ["L20_CU13", "no-cache"],
    exec_properties = {"gpu": "L20_CU13"},
)

py_test(
    name = "jit_cache_deep_gemm_test",
    srcs = ["jit_cache_deep_gemm_test.py"],
    deps = ["//rtp_llm:jit_cache_manager_lib"],
)

py_test(
    name = "jit_cache_manager_test",
    size = "large",
    srcs = [
        "jit_cache_manager_test.py",
    ],
    data = [
        "//:th_transformer_config",
    ],
    deps = [
        "//rtp_llm:config_ops",
        "//rtp_llm:jit_cache_manager_lib",
        "//rtp_llm:sdk",
        "//rtp_llm:torch",
        "//rtp_llm/model_loader/tipc",
        "//rtp_llm/test/utils:jit_sys_path_setup",
    ],
)

# Extra deps beyond the smoke framework for the JIT cache lifecycle smokes.
_JIT_SMOKE_EXTRA_DEPS = [
    "//rtp_llm:jit_cache_manager_lib",
    "//rtp_llm:safetensors",
    "//rtp_llm:sdk",
]

# Aone injects REMOTE_JIT_DIR; direct runs must provide it explicitly to verify
# the shared-cache lifecycle instead of passing on a private cold start.
custom_smoke_test(
    name = "jit_cache_deepseek_v2_lite",
    main = "jit_cache_smoke_test.py",
    smoke_args = "--warm_up 0 --hack_layer_num 2 --load_method scratch --test_block_num 40 --act_type BF16 --quantization FP8_PER_BLOCK --seq_size_per_block 64 --tp_size 2 --reuse_cache 1",
    args = ["JitCacheSmokeTest.test_deepseek_v2_lite"],
    gpu_type = ["H20_CU13"],
    tags = ["multi_device"],
    data = [
        "//:rtp_compute_ops",
        "//:th_transformer",
        "//:th_transformer_config",
        "//rtp_llm:sdk",
        "//rtp_llm/test/smoke:deepseek_v2_lite_task_info",
    ],
    deps = _JIT_SMOKE_EXTRA_DEPS + [":grpcio"],
)

# ROCm lifecycle coverage intentionally omits the CUDA IPC weight-update path.
custom_smoke_test(
    name = "jit_cache_qwen3_rocm",
    main = "jit_cache_smoke_test.py",
    smoke_args = "--warm_up 0 --use_swizzleA 1 --use_asm_pa 1 --disable_flashinfer_native 1 --use_aiter_pa 1 --seq_size_per_block 16 --act_type BF16 --test_block_num 1000 --reserver_runtime_mem_mb 70000",
    args = ["JitCacheSmokeTest.test_qwen3_rocm"],
    gpu_type = ["MI308X-ROCM7"],
    tags = ["rocm"],
    data = [
        "//:rtp_compute_ops",
        "//:th_transformer",
        "//:th_transformer_config",
        "//rtp_llm:sdk",
        "//rtp_llm/test/smoke:qwen3_8b_task_info",
    ],
    deps = _JIT_SMOKE_EXTRA_DEPS,
)

py_test(
    name = "ckpt_database_test",
    srcs = [
        "ckpt_database_test.py",
    ],
    deps = [
        "//rtp_llm:_ft_pickler",
        "//rtp_llm:config",
        "//rtp_llm:lora",
        "//rtp_llm:utils",
    ],
    data = [
        "//rtp_llm/utils/test:testdata",
    ],
)

py_test(
    # Verifies load_tensor_slice / copy-out on a real ROCm build (hip asserted).
    name = "ckpt_database_test_rocm",
    srcs = ["ckpt_database_test.py"],
    main = "ckpt_database_test.py",
    args = ["HandleRecyclingTest"],
    deps = [
        "//rtp_llm:_ft_pickler",
        "//rtp_llm:config",
        "//rtp_llm:lora",
        "//rtp_llm:utils",
    ],
    data = ["//rtp_llm/utils/test:testdata"],
    env = {"RTP_LLM_REQUIRE_ACCELERATOR": "1"},
    tags = ["rocm"],
    exec_properties = {'gpu': 'MI308X-ROCM7'},
)

py_test(
    name = "fuser_test",
    srcs = [
        "fuser_test.py",
    ],
    deps = [
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "util_test",
    srcs = [
        "util_test.py",
    ],
    deps = [
        "//rtp_llm:_ft_pickler",
        "//rtp_llm:fastapi",
        "//rtp_llm:psutil",
        "//rtp_llm:pynvml",
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "warmup_test",
    srcs = ["warmup_test.py"],
    deps = ["//rtp_llm:warmup"],
)

# Requires the native Torch wheel with large_segment_size_mb support.
py_test(
    name = "phase_allocator_test",
    srcs = ["phase_allocator_test.py"],
    deps = ["//rtp_llm:utils"],
    tags = ["gpu", "manual"],
)

py_test(
    name = "model_startup_test",
    srcs = ["model_startup_test.py"],
    deps = ["//rtp_llm:utils"],
)

py_test(
    name = "model_startup_group_test",
    srcs = ["model_startup_group_test.py", "model_startup_test.py"],
    deps = ["//rtp_llm:utils"],
)

py_test(
    name = "engine_startup_registration_test",
    srcs = ["engine_startup_registration_test.py", "model_startup_test.py"],
    data = ["//rtp_llm:ops/rtp_llm/rtp_llm_op.py"],
    deps = ["//rtp_llm:utils"],
)

py_test(
    name = "model_startup_cuda_test",
    srcs = ["model_startup_cuda_test.py", "phase_allocator_test.py"],
    deps = ["//rtp_llm:utils"],
    tags = ["gpu", "manual"],
)

py_test(
    name = "model_startup_integration_test",
    srcs = ["model_startup_integration_test.py", "model_startup_test.py"],
    deps = [
        "//rtp_llm/models_py:modules",
        "//rtp_llm:testlib",
    ],
    tags = ["manual"],
)

py_test(
    name = "glm5_startup_test",
    srcs = ["glm5_startup_test.py", "model_startup_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
)

py_test(
    name = "glm5_cmp_startup_test",
    srcs = ["glm5_cmp_startup_test.py"],
    deps = ["//rtp_llm:utils", "//rtp_llm/models_py:modules"],
)

py_test(
    name = "glm5_startup_cuda_test",
    srcs = [
        "glm5_startup_cuda_test.py",
        "glm5_startup_test.py",
        "model_startup_test.py",
        "phase_allocator_test.py",
    ],
    deps = ["//rtp_llm:utils", "//rtp_llm/models_py:models"],
    tags = ["gpu", "manual"],
)

py_test(
    name = "glm5_cp_pool_startup_test",
    srcs = [
        "glm5_cp_pool_startup_test.py",
        "glm5_startup_test.py",
        "model_startup_test.py",
        "phase_allocator_test.py",
    ],
    deps = ["//rtp_llm:utils", "//rtp_llm/models_py:models"],
    tags = ["gpu", "manual"],
)

py_test(
    name = "dsv41_startup_test",
    srcs = ["dsv41_startup_test.py", "glm5_startup_test.py", "model_startup_test.py"],
    deps = ["//rtp_llm:testlib", "//rtp_llm/models_py:models"],
)

py_test(
    name = "auxiliary_startup_test",
    srcs = ["auxiliary_startup_test.py", "dsv41_startup_test.py", "glm5_startup_test.py", "model_startup_test.py"],
    deps = ["//rtp_llm:utils", "//rtp_llm/models_py:models"],
    data = ["//rtp_llm:multimodal/multimodal_mixin_factory.py"],
)

py_test(
    name = "dsv41_startup_cuda_test",
    srcs = [
        "dsv41_startup_cuda_test.py",
        "dsv41_startup_test.py",
        "glm5_startup_test.py",
        "model_startup_test.py",
        "phase_allocator_test.py",
    ],
    deps = ["//rtp_llm:utils", "//rtp_llm/models_py:models"],
    tags = ["gpu", "manual"],
)

py_test(
    name = "hot_hook_runtime_test",
    srcs = [
        "hot_hook_runtime_test.py",
        "hot_hook_target.py",
    ],
    deps = [
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "process_manager_test",
    srcs = [
        "process_manager_test.py",
    ],
    deps = [
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "backend_restart_test",
    srcs = ["backend_restart_test.py"],
    deps = [
        "//rtp_llm:utils",
        "//rtp_llm/test/utils:test_util",
    ],
)

py_test(
    name = "backend_restart_process_test",
    srcs = ["backend_restart_process_test.py"],
    deps = [
        "//rtp_llm:utils",
        "//rtp_llm/test/utils:test_util",
    ],
    timeout = "moderate",
)

py_test(
    name = "process_lifecycle_test",
    srcs = ["process_lifecycle_test.py"],
    deps = ["//rtp_llm:utils"],
    timeout = "short",
)

py_test(
    name = "grpc_host_channel_pool_test",
    srcs = [
        "grpc_host_channel_pool_test.py",
    ],
    deps = [
        ":grpcio",
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "grpc_client_wrapper_test",
    srcs = ["grpc_client_wrapper_test.py"],
    deps = [
        ":grpcio",
        ":protobuf",
        "//rtp_llm:utils",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
        "//rtp_llm/metrics",
    ],
)

py_test(
    name = "grpc_util_test",
    srcs = ["grpc_util_test.py"],
    deps = [
        ":protobuf",
        "//rtp_llm:torch",
        "//rtp_llm:utils",
        "//rtp_llm/cpp/model_rpc/proto:model_rpc_service_py_proto",
    ],
)

py_test(
    name = "oom_diag_test",
    srcs = [
        "oom_diag_test.py",
    ],
    deps = [
        "//rtp_llm:utils",
    ],
    data = [
        "//:rtp_compute_ops",
        "//:th_transformer",
        "//:th_transformer_config",
    ],
    exec_properties = {"gpu": "L20_CU13"},
    tags = ["L20_CU13"],
)

py_test(
    name = "duplicated_kv_test",
    srcs = [
        "duplicated_kv_test.py",
    ],
    deps = [
        "//rtp_llm:_ft_pickler",
        "//rtp_llm:fastapi",
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "backend_registry_test",
    srcs = [
        "backend_registry_test.py",
    ],
    deps = [
        "//rtp_llm:utils",
    ],
)

py_test(
    name = "ppu_entrypoint_test",
    srcs = ["ppu_entrypoint_test.py"],
    deps = ["//rtp_llm:utils"],
    # Exercise the same lightweight entrypoint used by the PPU model target.
    data = ["//rtp_llm/models_py:ppu_entrypoint"],
)

py_test(
    name = "dsa_indexing_test",
    srcs = ["dsa_indexing_test.py"],
    data = ["//rtp_llm:utils/dsa_indexing.py"],
)

py_test(
    name = "gang_info_test",
    srcs = ["gang_info_test.py"],
    deps = ["//rtp_llm:utils"],
)


py_test(
    name = "signal_guard_test",
    srcs = ["signal_guard_test.py"],
    deps = ["//rtp_llm:utils"],
)

py_test(
    name = "drain_flag_test",
    srcs = ["drain_flag_test.py"],
    deps = ["//rtp_llm:utils"],
)
