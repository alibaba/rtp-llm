load(":defs.bzl", "SMOKE_FRAMEWORK_DEPS", "custom_smoke_test", "smoke_test")
package(default_visibility = ["//visibility:public"])

smoke_test(
    name = "glm54_mock_vit_cu13",
    task_info = "data/model/glm5/glm54_mock_vit_cu13.json",
    smoke_args = (
        "--act_type BF16 --use_local 1 --use_local_preprocess 1 " +
        "--tp_size 1 --world_size 4 --dp_size 4 --ep_size 4 " +
        "--max_seq_len 4096 --seq_size_per_block 64 --kernel_seq_size_per_block 64 " +
        "--fp8_kv_cache 1 --kv_cache_mem_mb 4096 --warm_up 0 " +
        "--concurrency_limit 1 --max_context_batch_size 1 --reuse_cache 0 " +
        "--enable_cuda_graph 0 --load_method fastsafetensors " +
        "--quantization FP8_PER_BLOCK --moe_strategy mega_moe " +
        "--use_all_gather 0 --use_deepep_moe 0 --use_deepep_low_latency 0"
    ),
    envs = ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
    env_inherit = ["GLM54_MOCK_CHECKPOINT"],
    data = ["data/model/llava/1.jpg", "data/model/llava/2.jpg"],
    gpu_type = ["SM103_CU13"],
)

# Exercise the static Decode-entry route with separate ViT, Prefill and
# Decode. TP=1 keeps all 64 sparse MLA query heads on each DP rank.
_GLM54_MOCK_PDV_LLM_ARGS = (
    "--act_type BF16 --use_local 1 --vit_separation 2 " +
    "--tp_size 1 --world_size 2 --dp_size 2 --ep_size 2 " +
    "--max_seq_len 4096 --seq_size_per_block 64 --kernel_seq_size_per_block 64 " +
    "--fp8_kv_cache 1 --kv_cache_mem_mb 4096 --warm_up 0 " +
    "--concurrency_limit 1 --max_context_batch_size 1 --reuse_cache 0 " +
    "--enable_cuda_graph 0 --load_method fastsafetensors " +
    "--quantization FP8_PER_BLOCK --moe_strategy mega_moe " +
    "--use_all_gather 0 --use_deepep_moe 0 --use_deepep_low_latency 0 " +
    "--cache_store_rdma_mode 0 --load_cache_timeout_ms 120000"
)
_GLM54_MOCK_PDV_FRONTEND_ARGS = "--act_type BF16 --role_type FRONTEND --max_seq_len 4096 --use_local 1 --warm_up 0"
_GLM54_MOCK_PDV_VIT_ARGS = (
    "--act_type BF16 --tp_size 1 --world_size 1 --use_local 1 " +
    "--use_local_preprocess 0 --mm_preprocess_max_workers 2 --warm_up 0"
)
_GLM54_MOCK_PDV_ENVS = {
    "frontend": [],
    "prefill": ["PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"],
    "decode": [
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "LOG_LEVEL=DEBUG",
    ],
    "vit": [],
}
_GLM54_MOCK_PDV_IMAGES = ["data/model/llava/1.jpg", "data/model/llava/2.jpg"]
_GLM54_MOCK_PDV_CHUNK_TOKENS = "256"

smoke_test(
    name = "glm54_mock_pdv_cu13",
    task_info = "data/model/glm5/glm54_mock_pdv_cu13.json",
    smoke_args = {
        "frontend": _GLM54_MOCK_PDV_FRONTEND_ARGS,
        "prefill": _GLM54_MOCK_PDV_LLM_ARGS + " --role_type PREFILL",
        "decode": _GLM54_MOCK_PDV_LLM_ARGS + " --role_type DECODE",
        "vit": _GLM54_MOCK_PDV_VIT_ARGS,
    },
    envs = _GLM54_MOCK_PDV_ENVS,
    env_inherit = ["GLM54_MOCK_CHECKPOINT"],
    data = _GLM54_MOCK_PDV_IMAGES,
    gpu_type = ["SM103_CU13"],
)

# A sequential cold/warm pass with Prefill prefix reuse and 256-token chunks.
smoke_test(
    name = "glm54_mock_pdv_chunked_reuse_cu13",
    task_info = "data/model/glm5/glm54_mock_pdv_chunked_reuse_cu13.json",
    smoke_args = {
        "frontend": _GLM54_MOCK_PDV_FRONTEND_ARGS,
        "prefill": _GLM54_MOCK_PDV_LLM_ARGS.replace("--reuse_cache 0", "--reuse_cache 1") + (
            " --role_type PREFILL --enable_device_cache 1 --enable_memory_cache 0" +
            " --enable_disk_cache 0 --enable_remote_cache 0 --prefill_chunk_size " +
            _GLM54_MOCK_PDV_CHUNK_TOKENS + " --enable_detail_log 1"
        ),
        "decode": _GLM54_MOCK_PDV_LLM_ARGS + " --role_type DECODE",
        "vit": _GLM54_MOCK_PDV_VIT_ARGS,
    },
    envs = _GLM54_MOCK_PDV_ENVS,
    test_envs = {
        "ENABLE_PREFILL_REQUEST_LOG": "1",
        "PYTHONNOUSERSITE": "1",
        "SAVE_HIDDEN_STATES": "False",
        "SAVE_LOGITS": "False",
        "SAVE_RESPONSE": "False",
        "SMOKE_START_FLEXLB_MASTER": "0",
        "SMOKE_VERIFY_PREFILL_CHUNK_SIZE": _GLM54_MOCK_PDV_CHUNK_TOKENS,
        "RTP_TEST_WATCHDOG_SECONDS": "5400",
        "STABILITY_REPEAT": "0",
        "VISIT_RETRY_TIME": "1",
    },
    env_inherit = ["GLM54_MOCK_CHECKPOINT"],
    data = _GLM54_MOCK_PDV_IMAGES,
    gpu_type = ["SM103_CU13"],
)

py_test(
    name = "prefill_chunk_verifier_test",
    srcs = [
        "prefill_chunk_verifier.py",
        "test/prefill_chunk_verifier_test.py",
    ],
    main = "test/prefill_chunk_verifier_test.py",
    env = {"GPU_COUNT": "0"},
    imports = [".."],
)

# Framework source files for cross-package smoke tests.
# Used as data dep (not srcs/deps) so internal smoke targets can merge their
# own smoke/ children through smoke.__path__ without duplicating runner srcs.
filegroup(
    name = "smoke_framework_srcs",
    srcs = glob(
        ["*.py"],
        exclude = ["*_test.py"],
    ),
)

py_test(
    name = "disk_path_preparation_test",
    srcs = glob(
        ["*.py"],
        exclude = ["entry.py"],
    ),
    main = "disk_path_preparation_test.py",
    imports = [".."],
    deps = [
        "//rtp_llm/test/utils:device_resource",
        "//rtp_llm/test/utils:maga_server_manager",
        "//rtp_llm/test/utils:test_util",
        "//rtp_llm:dashscope",
        "//rtp_llm:fastapi",
        "//rtp_llm:jieba",
        "//rtp_llm:json5",
        "//rtp_llm:openai",
        "//rtp_llm:partial_json_parser",
        "//rtp_llm:psutil",
        "//rtp_llm:pydantic",
        "//rtp_llm:testlib",
        "//rtp_llm:tiktoken",
        "//rtp_llm:uvicorn",
    ],
)


py_test(
    name = "openai_comparer_test",
    srcs = glob(
        ["*.py", "test/openai_comparer_test.py"],
        exclude = ["entry.py"],
    ),
    main = "test/openai_comparer_test.py",
    imports = [".."],
    deps = [
        "//rtp_llm/test/utils:device_resource",
        "//rtp_llm/test/utils:maga_server_manager",
        "//rtp_llm/test/utils:test_util",
        "//rtp_llm:dashscope",
        "//rtp_llm:fastapi",
        "//rtp_llm:jieba",
        "//rtp_llm:json5",
        "//rtp_llm:openai",
        "//rtp_llm:partial_json_parser",
        "//rtp_llm:psutil",
        "//rtp_llm:pydantic",
        "//rtp_llm:testlib",
        "//rtp_llm:tiktoken",
        "//rtp_llm:uvicorn",
    ],
)

py_test(
    name = "remote_cache_cleanup_test",
    srcs = glob(["*.py"], exclude = ["entry.py"]),
    main = "remote_cache_cleanup_test.py",
    imports = [".."],
    env = {"GPU_COUNT": "0"},
    deps = SMOKE_FRAMEWORK_DEPS,
)

py_test(
    name = "dash_cancel_state_test",
    srcs = [
        "dash_cancel_state.py",
        "dash_cancel_state_test.py",
    ],
)

py_test(
    name = "comparison_utils_test",
    srcs = [
        "comparison_utils.py",
        "comparison_utils_test.py",
    ],
)

exports_files([
    "entry.py",
    "data/prompt_candidates.json",
])

filegroup(
    name = "smoke_model_configs",
    srcs = glob(["data/model/**/*.json"]),
)

filegroup(
    name = "deepseek_v2_lite_task_info",
    srcs = ["data/model/deepseek_v2/q_r_mla_pymodel.json"],
)

filegroup(
    name = "qwen3_8b_task_info",
    srcs = ["data/model/qwen3/q_r_new_model_py.json"],
)

# ============================================================================
# Open-source smoke test suites (platform-grouped)
# ============================================================================

load("//rtp_llm/test/smoke:suites_h20_oss.bzl", "h20_oss_suites")
load("//rtp_llm/test/smoke:suites_cuda13.bzl", "cuda13_suites")
load("//rtp_llm/test/smoke:suites_sm8x.bzl", "sm8x_suites")
load("//rtp_llm/test/smoke:suites_sm100.bzl", "sm100_suites")
load("//rtp_llm/test/smoke:suites_sm120.bzl", "sm120_suites")
load("//rtp_llm/test/smoke:suites_rocm_oss.bzl", "rocm_oss_suites")
load("//rtp_llm/test/smoke:suites_remote_cache.bzl", "remote_cache_suites")
load("//rtp_llm/test/smoke:suites_pp.bzl", "pp_suites")
load("//rtp_llm/test/smoke:suites_ppu.bzl", "ppu_suites")


h20_oss_suites()
cuda13_suites()
sm8x_suites()
sm100_suites()
sm120_suites()
rocm_oss_suites()
remote_cache_suites()
pp_suites(gpu_type = ["H20_CU13"])
ppu_suites()

# ============================================================================
# Top-level CI suites (OSS plus public PPU tests)
# ============================================================================

test_suite(
    name = "maga_model_smoke_light",
    tests = [
        ":smoke_h20_dense",
        ":smoke_h20_eagle",
        ":smoke_sm8x_basic",
        ":smoke_sm120_basic",
        ":smoke_ppu_basic",
    ],
)

test_suite(
    name = "maga_model_smoke",
    tests = [
        ":smoke_h20_mla",
        ":smoke_h20_moe",
        ":smoke_h20_next",
        ":smoke_pp_ci",
        ":smoke_h20_kimi_linear",
        ":smoke_h20_grammar_heavy",
        ":smoke_cuda_remote_cache",
        ":smoke_h20_jit_remote_cache",
        ":smoke_rocm_basic",
        ":smoke_rocm_dense",
        ":smoke_rocm_moe",
        ":smoke_rocm_qwen35_mrope_cg",
        ":smoke_rocm_eagle",
        ":smoke_rocm_pd",
        ":smoke_rocm_embedding",
        ":smoke_rocm_jit_remote_cache",
        ":smoke_sm100_dense",
        ":smoke_sm100_moe",
        ":smoke_sm120_dense",
        ":smoke_sm120_moe",
        ":smoke_sm120_qwen4_exp",
        ":smoke_ppu_pd",
        ":smoke_ppu_qwen35_basic",
        ":smoke_ppu_qwen35_func",
    ],
)

# Supply QWEN4_EXP_CHECKPOINT for an expert-only ModelOpt NVFP4 checkpoint.
# These profiles reuse the generation, golden, QSA and cache assertions.
[
    custom_smoke_test(
        name = name,
        main = "qwen4_exp_smoke_test.py",
        smoke_args = "--load_method scratch --act_type BF16 --tp_size %d --ep_size %d --world_size %d --moe_strategy nvfp4_marlin --fp4_moe_op marlin --use_deepep_moe 0 --enable_fp32_lm_head 0 --reserver_runtime_mem_mb 4096 --max_seq_len 32768 --seq_size_per_block 128 --kernel_seq_size_per_block 128 --enable_cuda_graph 0 --reuse_cache 1" % (world_size, world_size, world_size) + speculative_args,
        gpu_type = [gpu],
        test_envs = {"QWEN4_REQUIRE_NVFP4": "1"},
        data = ["//rtp_llm:sdk", ":smoke_framework_srcs", "data/model/qwen4_exp/q_r_qwen4_exp_fp8_full.json"],
        deps = ["//rtp_llm:transformers"],
    )
    for name, speculative_args, gpu, world_size in [
        ("qwen4_exp_nvfp4_source_tp2", "", "H20", 2),
        ("qwen4_exp_nvfp4_source_tp2_mtp", " --sp_type mtp --sp_model_type qwen4_exp_mtp --sp_act_type BF16 --gen_num_per_cycle 3", "H20", 2),
        ("qwen4_exp_nvfp4_source_tp8_sm120", "", "RTX_5000_PRO_CU13", 8),
        ("qwen4_exp_nvfp4_source_tp8_mtp_sm120", " --sp_type mtp --sp_model_type qwen4_exp_mtp --sp_act_type BF16 --gen_num_per_cycle 3", "RTX_5000_PRO_CU13", 8),
    ]
]

# Frontend, a real FlexLB master, separate prefill/decode, and two ViT workers.
# Five real requests with the same image check that FlexLB keeps sending
# image computation to the ViT that already owns the cached embeddings.
smoke_test(
    name = "qwen3_vl_pd_multi_vit_cache_affinity",
    task_info = "data/model/qwen_vl/q_r_pd_multi_vit_cache_affinity.json",
    smoke_args = {
        "frontend": "--act_type BF16 --role_type FRONTEND --max_seq_len 4096 --use_local 1 --warm_up 0",
        "prefill": "--act_type BF16 --role_type PREFILL --tp_size 1 --world_size 1 --max_seq_len 4096 --kv_cache_mem_mb 1024 --load_cache_timeout_ms 120000 --cache_store_rdma_mode 0 --use_local 1 --warm_up 0 --enable_cuda_graph 0",
        "decode": "--act_type BF16 --role_type DECODE --tp_size 1 --world_size 1 --max_seq_len 4096 --kv_cache_mem_mb 1024 --load_cache_timeout_ms 120000 --cache_store_rdma_mode 0 --use_local 1 --warm_up 0 --enable_cuda_graph 0",
        "vit_0": "--act_type BF16 --tp_size 1 --world_size 1 --use_local 1 --use_local_preprocess 1 --warm_up 0",
        "vit_1": "--act_type BF16 --tp_size 1 --world_size 1 --use_local 1 --use_local_preprocess 1 --warm_up 0",
    },
    envs = {
        "vit_0": ["MM_CACHE_GPU_MAX_BYTES=2147483648", "MM_CACHE_CPU_MAX_BYTES=2147483648"],
        "vit_1": ["MM_CACHE_GPU_MAX_BYTES=2147483648", "MM_CACHE_CPU_MAX_BYTES=2147483648"],
    },
    data = ["//rtp_llm/flexlb:flexlb_jar", "//rtp_llm/flexlb:smoke_java_runtime"],
    gpu_type = ["SM103_CU13"],
    sleep_time_qr = 2,
    test_envs = {
        "SMOKE_START_FLEXLB_MASTER": "1",
        "SMOKE_ASSERT_VIT_CACHE_AFFINITY": "1",
        "SMOKE_AFFINITY_RECHECK_DELAY_SECONDS": "125",
    },
)

custom_smoke_test(
    name = "deepseek_v41_flash_ced_dspark_pd_cp2_dp2_sm100_arm",
    main = "deepseek_v41_full_contract_test.py",
    smoke_args = "--tp_size 2 --ep_size 2 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --kernel_seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 24576 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --prefill_cp_kv_cache_sharded 1 --prefill_cp_size 2 --sp_type dspark --sp_model_type deepseek_v41_dspark --sp_act_type BF16 --gen_num_per_cycle 3 --resident_weights_mode dev",
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract", "pd_contract", "dspark_contract"],
    # Cold-path budget: the two ~94 GiB engram shards stage under NAS
    # contention from the concurrent lane tests (the 0731 case loads the
    # same 476 GB checkpoint in parallel), which stretches the measured
    # solo cold run (~1777s) past 3600s; same cold-NAS-variance reason
    # v4_pro carries 3600 over the 1800 default.
    test_envs = {"RTP_TEST_WATCHDOG_SECONDS": "5400"},
    data = [
        "//rtp_llm:sdk",
        "data/model/deepseek_v41/full_feature_cp2_dp2.json",
        "deepseek_v41_contract_test.py",
        "deepseek_v41_pd_contract_test.py",
        "deepseek_v41_dspark_contract_test.py",
    ],
    deps = ["//rtp_llm/resident_weights"],
)

custom_smoke_test(
    name = "deepseek_v41_flash_tp4_ep4_graph_sm100_arm",
    main = "deepseek_v41_contract_test.py",
    smoke_args = "--tp_size 4 --ep_size 4 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --enable_cuda_graph 1 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768",
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract"],
    data = ["//rtp_llm:sdk"],
)

custom_smoke_test(
    name = "deepseek_v41_flash_ced_bounded_pd_cp2_tp2_sm100_arm",
    main = "deepseek_v41_pd_contract_test.py",
    smoke_args = "--tp_size 2 --ep_size 2 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --kernel_seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --prefill_cp_kv_cache_sharded 1 --prefill_cp_size 2",
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract", "pd_contract"],
    data = ["//rtp_llm:sdk", "deepseek_v41_contract_test.py"],
)

custom_smoke_test(
    name = "deepseek_v41_flash_dspark_tp4_ep4_graph_sm100_arm",
    main = "deepseek_v41_dspark_contract_test.py",
    smoke_args = "--tp_size 4 --ep_size 4 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --enable_cuda_graph 1 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768 --sp_type dspark --sp_model_type deepseek_v41_dspark --sp_act_type BF16 --gen_num_per_cycle 3 --decode_capture_config 1,2,4",
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract", "dspark_contract"],
    data = ["//rtp_llm:sdk", "deepseek_v41_contract_test.py"],
)
py_test(
    name = "glm54_mock_gates_test",
    srcs = ["glm54_mock_gates_test.py", "data/model/glm5/glm54_mock_gates.py"],
    imports = [".."],
    legacy_create_init = 0,
)

# Both roles share one eight-GPU SM103 host, matching the GLM5.3 CP8/DP8 smoke.
py_test(
    name = "glm54_loop_vit_pd_sm103",
    main = "glm54_loop_vit_pd_sm103.py",
    srcs = glob(["*.py"], exclude = ["*_test.py"]) + ["data/model/glm5/glm54_mock_gates.py"],
    imports = [".."],
    data = [
        "glm54_fake_vit_spec.json",
        "glm54_loop_vit_roles.json",
        "//rtp_llm:sdk",
    ],
    deps = SMOKE_FRAMEWORK_DEPS,
    legacy_create_init = 0,
    timeout = "eternal",
    env = {
        "GPU_COUNT": "8",
        "SMOKE_SERVER_START_TIMEOUT_S": "1500",
        "RTP_LLM_RANK_STARTUP_TIMEOUT_S": "1200",
        "SMOKE_SERVER_STOP_TIMEOUT_S": "120",
    },
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "8"},
    tags = ["manual", "smoke_case", "SM103_CU13"],
)

# Native checkpoint config, processor and MRoPE transport. The small BF16
# fixture is quantized on load; the real checkpoint remains a separate gate.
_GLM54_NATIVE_PDV_LLM_ARGS = _GLM54_MOCK_PDV_LLM_ARGS.replace(
    "--moe_strategy mega_moe", "--moe_strategy mega_moe_fp8_se"
)

_GLM54_NATIVE_PDV_ROLE_ARGS = {
    "frontend": _GLM54_MOCK_PDV_FRONTEND_ARGS,
    "prefill": _GLM54_NATIVE_PDV_LLM_ARGS.replace("--reuse_cache 0", "--reuse_cache 1") + (
        " --role_type PREFILL --enable_device_cache 1 --enable_memory_cache 0" +
        " --enable_disk_cache 0 --enable_remote_cache 0 --prefill_chunk_size " +
        _GLM54_MOCK_PDV_CHUNK_TOKENS + " --enable_detail_log 1"
    ),
    "decode": _GLM54_NATIVE_PDV_LLM_ARGS + " --role_type DECODE",
    "vit": _GLM54_MOCK_PDV_VIT_ARGS,
}
_GLM54_NATIVE_PDV_ENVS = {
    role: envs + ["GLM54_MLA_V32_CACHE=1"]
    for role, envs in _GLM54_MOCK_PDV_ENVS.items()
}
_GLM54_NATIVE_PDV_TEST_ENVS = {
    "ENABLE_PREFILL_REQUEST_LOG": "1",
    "PYTHONNOUSERSITE": "1",
    "SAVE_HIDDEN_STATES": "False",
    "SAVE_LOGITS": "False",
    "SAVE_RESPONSE": "False",
    "SMOKE_START_FLEXLB_MASTER": "0",
    "SMOKE_VERIFY_PREFILL_CHUNK_SIZE": _GLM54_MOCK_PDV_CHUNK_TOKENS,
    "RTP_TEST_WATCHDOG_SECONDS": "5400",
    "STABILITY_REPEAT": "0",
    "VISIT_RETRY_TIME": "1",
}

smoke_test(
    name = "glm54_native_mock_pdv_chunked_reuse_cu13",
    task_info = "data/model/glm5/glm54_native_mock_pdv_chunked_reuse_cu13.json",
    smoke_args = _GLM54_NATIVE_PDV_ROLE_ARGS,
    envs = _GLM54_NATIVE_PDV_ENVS,
    test_envs = _GLM54_NATIVE_PDV_TEST_ENVS,
    env_inherit = ["GLM54_NATIVE_MOCK_CHECKPOINT"],
    data = _GLM54_MOCK_PDV_IMAGES,
    gpu_type = ["SM103_CU13"],
)

smoke_test(
    name = "glm54_native_mock_pdv_chunked_reuse_cu13_video",
    task_info = "data/model/glm5/glm54_native_mock_pdv_chunked_reuse_cu13_video.json",
    smoke_args = _GLM54_NATIVE_PDV_ROLE_ARGS,
    envs = _GLM54_NATIVE_PDV_ENVS,
    test_envs = _GLM54_NATIVE_PDV_TEST_ENVS,
    env_inherit = ["GLM54_NATIVE_MOCK_CHECKPOINT"],
    gpu_type = ["SM103_CU13"],
)

# The optimized local profile matches formal P4/D4 serving. ViT uses the
# final Decode GPU, so these tests reserve eight devices, not nine.
_GLM54_OPTIMIZED_SMOKE_SRCS = glob(["*.py"], exclude = ["*_test.py"])
_GLM54_OPTIMIZED_SMOKE_DEPS = SMOKE_FRAMEWORK_DEPS + ["//tools:glm54_pdv_profile"]
_GLM54_OPTIMIZED_SMOKE_ENVS = {
    "GPU_COUNT": "8",
    "PYTHONNOUSERSITE": "1",
    "SMOKE_START_FLEXLB_MASTER": "0",
    "SAVE_HIDDEN_STATES": "False",
    "SAVE_LOGITS": "False",
    "SAVE_RESPONSE": "False",
    "STABILITY_REPEAT": "0",
    "VISIT_RETRY_TIME": "1",
}

py_test(
    name = "glm54_native_optimized_pdv_cp4_sm103",
    main = "glm54_optimized_pdv_smoke.py",
    srcs = _GLM54_OPTIMIZED_SMOKE_SRCS,
    args = ["--task-info", "data/model/glm5/glm54_native_mock_pdv_chunked_reuse_cu13.json"],
    data = _GLM54_MOCK_PDV_IMAGES + [
        "//rtp_llm:sdk",
        "data/model/glm5/glm54_native_mock_pdv_chunked_reuse_cu13.json",
        "data/prompt_candidates.json",
    ],
    deps = _GLM54_OPTIMIZED_SMOKE_DEPS,
    imports = [".."],
    legacy_create_init = 0,
    timeout = "eternal",
    env = _GLM54_OPTIMIZED_SMOKE_ENVS,
    env_inherit = ["GLM54_NATIVE_MOCK_CHECKPOINT", "REMOTE_JIT_DIR"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "8"},
    tags = ["manual", "smoke_case", "SM103_CU13"],
)

py_test(
    name = "glm54_native_optimized_pdv_cp4_sm103_video",
    main = "glm54_optimized_pdv_smoke.py",
    srcs = _GLM54_OPTIMIZED_SMOKE_SRCS,
    args = ["--task-info", "data/model/glm5/glm54_native_mock_pdv_chunked_reuse_cu13_video.json"],
    data = [
        "//rtp_llm:sdk",
        "data/model/glm5/glm54_native_mock_pdv_chunked_reuse_cu13_video.json",
        "data/prompt_candidates.json",
    ],
    deps = _GLM54_OPTIMIZED_SMOKE_DEPS,
    imports = [".."],
    legacy_create_init = 0,
    timeout = "eternal",
    env = _GLM54_OPTIMIZED_SMOKE_ENVS,
    env_inherit = ["GLM54_NATIVE_MOCK_CHECKPOINT", "REMOTE_JIT_DIR"],
    exec_properties = {"gpu": "SM103_CU13", "gpu_count": "8"},
    tags = ["manual", "smoke_case", "SM103_CU13"],
)
