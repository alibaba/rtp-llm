load(":defs.bzl", "custom_smoke_test", "smoke_test")
load(":suites_timeout_recovery.bzl", "timeout_recovery_suites")
load("@arch_config//:arch_select.bzl", "cuda13_x86_test_gpu")
package(default_visibility = ["//visibility:public"])

# Native cache-stack smoke: real disk/SDK transfers, RPC deadlines and the
# background frozen-task recovery worker, without loading model weights.
test_suite(
    name = "smoke_cache_timeout_recovery_native",
    tests = [
        "//rtp_llm/cpp/cache/block_tree_cache/transfer/test:local_timeout_recovery_smoke_test",
        "//rtp_llm/cpp/cache/block_tree_cache/storage_backend/kvcm/test:kvcm_timeout_recovery_smoke_test",
    ],
    tags = ["manual"],
)

timeout_recovery_suites()

py_test(
    name = "timeout_recovery_checks_test",
    srcs = ["timeout_recovery_checks.py", "timeout_recovery_checks_test.py"],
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

py_test(
    name = "cache_timing_checks_test",
    srcs = ["cache_timing_checks.py", "cache_timing_checks_test.py"],
)

py_test(
    name = "eplb_smoke_checks_test",
    srcs = [
        "eplb_smoke_checks.py",
        "eplb_smoke_checks_test.py",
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

# This helper links the selected SDK RPM without the RTP model stack.
# Published SDKs require the corresponding CUDA runtime even for CPU buffers.
cc_binary(
    name = "pace_sdk_smoke",
    testonly = True,
    srcs = ["pace_sdk_smoke.cc"],
    # The paired SDK RPM uses the C++11 string ABI; --config=cpu uses ABI 0.
    copts = ["-std=c++17", "-U_GLIBCXX_USE_CXX11_ABI", "-D_GLIBCXX_USE_CXX11_ABI=1"],
    deps = [
        "//3rdparty/3fs:hf3fs",
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client",
        "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_client_headers",
        "@grpc//:grpc++",
        "@havenask//aios/alog:alog",
        "@havenask//aios/autil:lock_free",
        "@havenask//aios/autil:string_helper",
    ],
)

py_library(
    name = "pace_smoke_fixture",
    srcs = [
        "pace_fixture.py", "remote_kvcm_server.py",
    ],
    deps = ["//rtp_llm:psutil", "//rtp_llm:requests", "//rtp_llm/test/utils:test_util"],
)

py_test(
    name = "remote_kvcm_server_test",
    srcs = ["remote_kvcm_server_test.py"],
    deps = [":pace_smoke_fixture"],
    legacy_create_init = 0,
)

_PACE_SMOKE_DATA = [
    ":pace_sdk_smoke",
    "//3rdparty/remote_kv_cache_manager:remote_kv_cache_manager_server_bin",
]

py_test(
    name = "remote_cache_pace_contract",
    srcs = ["pace_contract_smoke.py"],
    main = "pace_contract_smoke.py",
    deps = [":pace_smoke_fixture"],
    data = _PACE_SMOKE_DATA,
    args = ["--sdk", "$(location :pace_sdk_smoke)"],
    # The contract uses CPU buffers with either a CPU-only or CUDA SDK.
    tags = ["manual", "smoke_case", "no-remote", "requires-pace"],
    timeout = "long",
    legacy_create_init = 0,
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

h20_oss_suites()
cuda13_suites()
sm8x_suites()
sm100_suites()
sm120_suites()
rocm_oss_suites()
remote_cache_suites()

# ============================================================================
# Top-level CI suites (OSS tests only)
# Internal-only tests live in //internal_source/rtp_llm/test/smoke:maga_model_smoke_internal{_light}
# ============================================================================

test_suite(
    name = "maga_model_smoke_light",
    tests = [
        ":smoke_h20_dense",
        ":smoke_h20_eagle",
        ":smoke_sm8x_basic",
        ":smoke_sm120_basic",
    ],
)

test_suite(
    name = "maga_model_smoke",
    tests = [
        ":smoke_h20_mla",
        ":smoke_h20_moe",
        ":smoke_h20_next",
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
    ],
)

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
    data = [
        ":flexlb_runtime_bundle",
    ],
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
    smoke_args = "--tp_size 2 --ep_size 2 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --kernel_seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 24576 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --prefill_cp_kv_cache_sharded 1 --prefill_cp_size 2 --sp_type dspark --sp_model_type deepseek_v41_dspark --sp_act_type BF16 --gen_num_per_cycle 3",
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract", "pd_contract", "dspark_contract"],
    data = [
        "//rtp_llm:sdk",
        "data/model/deepseek_v41/full_feature_cp2_dp2.json",
        "cache_timing_checks.py",
        "deepseek_v41_contract_test.py",
        "deepseek_v41_pd_contract_test.py",
        "deepseek_v41_dspark_contract_test.py",
    ],
)

custom_smoke_test(
    name = "deepseek_v41_flash_ced_dspark_pd_cp2_dp2_sm100_eplb",
    main = "deepseek_v41_eplb_contract_test.py",
    smoke_args = "--tp_size 2 --ep_size 2 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --kernel_seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 24576 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --prefill_cp_kv_cache_sharded 1 --prefill_cp_size 2 --sp_type dspark --sp_model_type deepseek_v41_dspark --sp_act_type BF16 --gen_num_per_cycle 3 --eplb_mode ALL --redundant_expert 32 --eplb_update_time 4 --eplb_stats_window_size 4 --eplb_metrics_report_interval 4",
    gpu_type = [cuda13_x86_test_gpu()],
    tags = ["dsv41_cuda13", "model_contract", "pd_contract", "dspark_contract", "eplb_contract"],
    data = [
        "//rtp_llm:sdk",
        "data/model/deepseek_v41/full_feature_cp2_dp2_mega_se.json",
        "cache_timing_checks.py",
        "deepseek_v41_contract_test.py",
        "deepseek_v41_pd_contract_test.py",
        "deepseek_v41_dspark_contract_test.py",
        "deepseek_v41_full_contract_test.py",
        "eplb_smoke_checks.py",
    ],
)

custom_smoke_test(
    name = "deepseek_v41_flash_tp4_ep4_graph_sm100_arm",
    main = "deepseek_v41_contract_test.py",
    smoke_args = "--tp_size 4 --ep_size 4 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --enable_cuda_graph 1 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768",
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract"],
    data = ["//rtp_llm:sdk"],
)

_V41_PRECISE_ARGS = "--tp_size 2 --ep_size 2 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --kernel_seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768 --cache_store_rdma_mode 0 --use_local 1 --load_cache_timeout_ms 120000 --prefill_cp_kv_cache_sharded 1 --prefill_cp_size 2"

custom_smoke_test(
    name = "deepseek_v41_flash_ced_bounded_pd_cp2_tp2_sm100_arm",
    main = "deepseek_v41_pd_contract_test.py",
    smoke_args = _V41_PRECISE_ARGS,
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract", "pd_contract"],
    data = ["//rtp_llm:sdk", "cache_timing_checks.py", "deepseek_v41_contract_test.py"],
)

custom_smoke_test(
    name = "deepseek_v41_flash_dspark_tp4_ep4_graph_sm100_arm",
    main = "deepseek_v41_dspark_contract_test.py",
    smoke_args = "--tp_size 4 --ep_size 4 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --enable_cuda_graph 1 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768 --sp_type dspark --sp_model_type deepseek_v41_dspark --sp_act_type BF16 --gen_num_per_cycle 3 --decode_capture_config 1,2,4",
    gpu_type = ["SM100_ARM_CU13"],
    tags = ["dsv41_cuda13", "model_contract", "dspark_contract"],
    data = ["//rtp_llm:sdk", "deepseek_v41_contract_test.py"],
)

# SM103 x86 twin of the case above: same target/draft/DSpARK graph coverage,
# single-node execution (--use_local 1) instead of the PD/CP2 multi-node shape,
# so it fits the 4-GPU SM103 x86 pool. Checkpoint comes from CHECKPOINT_PATH
# (DeepSeek-V4.1-Flash); the DSpARK draft weights live in the same release
# checkpoint and the test sets --sp_checkpoint_path itself.
custom_smoke_test(
    name = "deepseek_v41_flash_dspark_tp4_ep4_graph_sm103_x86",
    main = "deepseek_v41_dspark_contract_test.py",
    smoke_args = "--tp_size 4 --ep_size 4 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --enable_cuda_graph 1 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768 --use_local 1 --cache_store_rdma_mode 0 --sp_type dspark --sp_model_type deepseek_v41_dspark --sp_act_type BF16 --gen_num_per_cycle 3 --decode_capture_config 1,2,4",
    gpu_type = [cuda13_x86_test_gpu()],
    tags = ["dsv41_cuda13", "model_contract", "dspark_contract"],
    data = ["//rtp_llm:sdk", "deepseek_v41_contract_test.py"],
)

# Non-speculative SM103 x86 twin: the same request contract without
# --sp_type dspark. It exists as a control for the shared decode path - a
# prefix-reuse mismatch that reproduces here as well is not DSpARK's - and as
# plain decode coverage for the single-node SM103 lane.
custom_smoke_test(
    name = "deepseek_v41_flash_tp4_ep4_graph_sm103_x86",
    main = "deepseek_v41_contract_test.py",
    smoke_args = "--tp_size 4 --ep_size 4 --dp_size 1 --world_size 4 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 128 --max_seq_len 4096 --max_context_batch_size 1 --concurrency_limit 4 --enable_cuda_graph 1 --reuse_cache 1 --load_method fastsafetensors --reserver_runtime_mem_mb 32768 --use_local 1 --cache_store_rdma_mode 0",
    gpu_type = [cuda13_x86_test_gpu()],
    tags = ["dsv41_cuda13", "model_contract", "no_dspark_control"],
    data = ["//rtp_llm:sdk", "deepseek_v41_contract_test.py"],
)

_V41_MASKS = ["000", "100", "010", "001", "110", "101", "011", "111"]

[
    custom_smoke_test(
        name = "dsv41_precise_" + tier + "_" + mask + platform_suffix,
        main = "dsv41_precise_smoke.py",
        args = ["--mask", mask, "--tier", tier],
        smoke_args = _V41_PRECISE_ARGS,
        gpu_type = [gpu],
        tags = ["dsv41_cuda13", "model_contract", "pd_contract"],
        data = [
            "//rtp_llm:sdk",
            "cache_timing_checks.py",
            "deepseek_v41_contract_test.py",
            "deepseek_v41_pd_contract_test.py",
            "dsv41_precise_probe.py",
            "registration_inputs.py",
            "registration_tree_capture.py",
            "registration_tree_gdb.py",
        ],
    )
    for platform_suffix, gpu in [("", "SM100_ARM_CU13"), ("_sm103_x86", cuda13_x86_test_gpu())]
    for tier, mask in [("device", mask) for mask in _V41_MASKS] + [("host", "100"), ("disk", "100")]
]

test_suite(
    name = "dsv41_precise_toggle_matrix_smoke",
    tests = [":dsv41_precise_device_" + mask for mask in _V41_MASKS],
    tags = ["manual"],
)

test_suite(
    name = "dsv41_precise_tier_restore_smoke",
    tests = [":dsv41_precise_device_100", ":dsv41_precise_host_100", ":dsv41_precise_disk_100"],
    tags = ["manual"],
)

# The suite gives independent services their own GPU locks, output archives and timeouts.
_REGISTRATION_CASES = [
    ("ordinary_cp1_" + mask, "ordinary", 1, mask, "normal")
    for mask in ["000", "100", "010", "001", "110", "101", "011", "111"]
] + [
    ("ordinary_cp2", "ordinary", 2, "111", "normal"),
    ("mtp_cp1", "mtp", 1, "111", "normal"),
    ("mtp_cp2", "mtp", 2, "111", "normal"),
    ("dspark_cp1", "dspark", 1, "111", "normal"),
    ("dspark_cp2", "dspark", 2, "111", "normal"),
    ("overlap", "ordinary", 1, "111", "overlap"),
    ("cancel_fallback_cp2", "ordinary", 2, "111", "cancel"),
]

[
    custom_smoke_test(
        name = "dsv4_registration_" + name,
        main = "dsv4_precise_registration_smoke.py",
        args = ["--mode", mode, "--cp", str(cp), "--mask", mask, "--case", case],
        smoke_args = "--world_size %d --tp_size 1 --fp8_kv_cache 1" % (cp + 1),
        gpu_type = ["SM103_CU13"],
        data = ["//rtp_llm:sdk", "registration_inputs.py", "registration_lifecycle.py", "registration_writer_probe.py", "registration_tree_gdb.py", "registration_tree_capture.py"],
    )
    for name, mode, cp, mask, case in _REGISTRATION_CASES
]

test_suite(
    name = "dsv4_precise_registration_smoke",
    tests = [":dsv4_registration_" + case[0] for case in _REGISTRATION_CASES],
    tags = ["manual"],
)

_DEVICE_RESUME_CASES = [
    ("dsv4_device_resume_mask_" + mask, "ordinary", 1, mask, "matrix", 0)
    for mask in ["000", "100", "010", "001", "110", "101", "011", "111"]
] + [
    ("deepseek_v4_tail_reuse_4layer_pd_sm103", "ordinary", 1, "100", "tail", 1320),
    ("deepseek_v4_common_prefix_f800_cp2_pd_sm103", "ordinary", 2, "010", "fork", 2000),
    ("deepseek_v4_tail_reuse_4layer_cp4_1300_prefill_sm103", "ordinary", 4, "100", "tail", 2000),
    ("deepseek_v4_tail_reuse_4layer_mtp_cp2_1300_to_1320_pd_sm103", "mtp", 2, "110", "tail", 1320),
    ("deepseek_v4_tail_reuse_dspark_cp2_1300_to_2000_pd_sm103", "dspark", 2, "100", "tail", 2000),
]

[
    custom_smoke_test(
        name = name,
        main = "dsv4_device_resume_smoke.py",
        args = ["--mode", mode, "--cp", str(cp), "--mask", mask, "--case", case, "--length", str(length)],
        smoke_args = "--world_size %d --tp_size 1 --fp8_kv_cache 1" % (4 if cp == 4 else cp + 1),
        gpu_type = ["SM103_CU13"],
        data = [
            "//rtp_llm:sdk",
            "device_resume_attention.py",
            "device_resume_compress.py",
            "device_resume_probe.py",
            "device_resume_draft.py",
            "dsv4_precise_registration_smoke.py",
            "registration_inputs.py",
            "registration_lifecycle.py",
            "registration_writer_probe.py",
            "registration_tree_gdb.py",
            "registration_tree_capture.py",
        ],
    )
    for name, mode, cp, mask, case, length in _DEVICE_RESUME_CASES
]

test_suite(
    name = "dsv4_precise_toggle_matrix_smoke",
    tests = [":dsv4_device_resume_mask_" + mask for mask in ["000", "100", "010", "001", "110", "101", "011", "111"]] + [":dsv4_registration_cancel_fallback_cp2"],
    tags = ["manual"],
)
