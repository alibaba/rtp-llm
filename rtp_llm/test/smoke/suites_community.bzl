load("//rtp_llm/test/smoke:defs.bzl", "custom_smoke_test", "smoke_test")

_ERNIE55_CKPT = (
    "/mnt/fuse/smoke-test/hf/"
    + "baidu--ERNIE-5.5-Flash-Base--028544b2ffceea189b2d8768ed2b9d09b06f2343"
)

_LONGCAT_CKPT = (
    "/mnt/fuse/smoke-test/hf/"
    + "meituan-longcat--LongCat-2.5--1399d30446b9a4703629449b9da8a4dadf37e3a5"
)

_HY4_FLASH_CKPT = (
    "/mnt/fuse/smoke-test/hf/"
    + "Tencent-Hunyuan--Hy4-flash-FP8--02b4409ce1b001a6fea1cf13f58b7b84be00c1eb"
)

_INKLING2_MINI_CKPT = (
    "/mnt/fuse/smoke-test/hf/"
    + "thinkingmachines--Inkling-2-Mini--1040c7393f82a68d2b0ae53d241c71e440ac7e17"
)

_HY4_MEDIA = [
    "data/model/llava/1.jpg",
    "data/model/llava/2.jpg",
    "data/model/llava/high_res_image.jpeg",
    "data/model/llava/1.mp4",
]

_FASTSAFETENSORS_CONFIG_JSON = (
    '{"chunked_loading":false,"max_concurrent_producers":4,"queue_size":2,'
    + '"max_broadcast_bucket_bytes":536870912,"max_broadcast_tensor_bytes":134217728}'
)

_LONGCAT_FASTSAFETENSORS_CONFIG_JSON = (
    '{"chunked_loading":true,"max_batch_bytes":4294967296,"max_io_chunk_bytes":2147483648,'
    + '"max_concurrent_producers":2,"queue_size":2,'
    + '"max_broadcast_bucket_bytes":1073741824,"max_broadcast_tensor_bytes":268435456}'
)

def community_smoke_suites():
    """Register opt-in community model JSON smoke targets and suites (manual-only).

    None of these suites or targets are wired into maga_model_smoke*, default
    wildcard runs, or automated CI jobs; invoke explicitly by target name.
    """

    # ------------------------------------------------------------------------
    # ERNIE-5.5-Flash & ECHO MTP (DP4+EP4)
    # ------------------------------------------------------------------------
    ernie55_common = (
        "--act_type BF16 --use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 "
        + "--seq_size_per_block 256 --max_seq_len 8192 --load_method fastsafetensors "
        + "--fake_balance_expert 0 --reuse_cache 1 --enable_device_cache 1 "
        + "--enable_memory_cache 0 --frontend_server_count 1 "
        + "--max_context_batch_size 4 --concurrency_limit 8 --warm_up 0 "
        + "--startup_health_check_timeout 3600 "
        + "--sp_type mtp --sp_model_type ernie5_5_mtp "
        + "--sp_checkpoint_path "
        + _ERNIE55_CKPT
        + " --sp_act_type BF16 --gen_num_per_cycle 1 "
        + "--kv_cache_mem_mb 32768 --reserver_runtime_mem_mb 32768"
    )
    smoke_test(
        name = "ernie55_flash_dp4_ep4_mtp_sm103",
        task_info = "data/model/ernie55/q_r_ernie55_dp4_ep4_mtp_sm103.json",
        smoke_args = (
            "--tp_size 1 --dp_size 4 --ep_size 4 --world_size 4 "
            + "--enable_cuda_graph 1 --decode_capture_config 1,2,4 "
            + ernie55_common
        ),
        envs = [
            "RTP_LLM_STREAM_ASYNC=1",
            "RTP_LLM_DROP_BROAD_SYNC=1",
            "RTP_LLM_DEVICE_INPUT=1",
        ],
        test_envs = {
            "FASTSAFETENSORS_CONFIG_JSON": _FASTSAFETENSORS_CONFIG_JSON,
            "RTP_TEST_WATCHDOG_SECONDS": "3600",
        },
        sleep_time_qr = 0,
        gpu_type = ["SM103_CU13"],
        tags = ["community", "ernie55", "model_contract"],
    )

    native.test_suite(
        name = "smoke_community_ernie55",
        tags = ["manual", "community"],
        tests = [
            ":ernie55_flash_dp4_ep4_mtp_sm103",
            ":ernie55_flash_preview_dp4_ep4_dspark_sm103",
        ],
    )

    custom_smoke_test(
        name = "ernie55_flash_preview_dp4_ep4_dspark_sm103",
        main = "community/ernie55/ernie55_preview_smoke_test.py",
        args = ["--mode", "dp", "--fixture", "data/model/ernie55/preview_dp4_ep4_dspark_sm103.json"],
        smoke_args = "--tp_size 1 --dp_size 4 --ep_size 4 --world_size 4 --use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 --act_type BF16 --fp8_kv_cache 1 --seq_size_per_block 256 --max_seq_len 8192 --load_method fastsafetensors --fake_balance_expert 0 --reuse_cache 1 --enable_device_cache 1 --enable_memory_cache 1 --memory_cache_size_mb 4096 --frontend_server_count 1 --max_context_batch_size 4 --concurrency_limit 8 --enable_cuda_graph 1 --decode_capture_config 1,2,4 --warm_up 0 --sp_type dspark --sp_model_type ernie5_5_dspark --sp_act_type BF16 --gen_num_per_cycle 7 --kv_cache_mem_mb 32768 --reserver_runtime_mem_mb 32768",
        gpu_type = ["SM103_CU13"],
        test_envs = {
            "CHECKPOINT_PATH": "baidu/ERNIE-5.5-Flash-Preview",
            "FASTSAFETENSORS_CONFIG_JSON": _FASTSAFETENSORS_CONFIG_JSON,
            "FLASH_MLA_NO_L2_PERSIST": "1",
            "GRPC_CLIENT_CHANNEL_BACKUP_POLL_INTERVAL_MS": "500",
            "RTP_TEST_WATCHDOG_SECONDS": "5400",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "RTP_LLM_STREAM_ASYNC": "1",
            "RTP_LLM_DROP_BROAD_SYNC": "1",
            "RTP_LLM_DEVICE_INPUT": "1",
        },
        tags = ["manual", "community", "ernie55", "ernie55_preview", "model_contract", "dp_contract", "graph_contract"],
        data = [
            "//rtp_llm:sdk",
            "data/model/ernie55/preview_dp4_ep4_dspark_sm103.json",
        ],
        deps = [
            "//rtp_llm:requests",
            "//rtp_llm:transformers",
        ],
    )

    # ------------------------------------------------------------------------
    # LongCat-2.5 (full 56 layers, colocated DP8+EP8+FP8_PER_BLOCK+MTP=3)
    # ------------------------------------------------------------------------
    smoke_test(
        name = "longcat_2_5_dp8_ep8_mtp_sm103",
        task_info = "data/model/longcat/q_r_longcat_2_5_dp8_ep8_mtp_sm103.json",
        smoke_args = (
            "--act_type BF16 --quantization FP8_PER_BLOCK --fp8_kv_cache 1 "
            + "--load_method fastsafetensors --tp_size 1 --dp_size 8 --ep_size 8 --world_size 8 "
            + "--use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 "
            + "--moe_strategy fp8_per_block_pure_dp --max_seq_len 24576 --seq_size_per_block 256 "
            + "--kernel_seq_size_per_block 128 --reserver_runtime_mem_mb 16384 --kv_cache_mem_mb 6144 "
            + "--reuse_cache 1 --enable_device_cache 1 --enable_memory_cache 0 "
            + "--frontend_server_count 1 --concurrency_limit 8 --max_context_batch_size 4 "
            + "--enable_cuda_graph 1 --decode_capture_config 1,2,4 --warm_up 0 "
            + "--startup_health_check_timeout 5400 "
            + "--sp_type mtp --sp_model_type longcat_2_5_mtp "
            + "--sp_checkpoint_path "
            + _LONGCAT_CKPT
            + " --sp_act_type BF16 --gen_num_per_cycle 3"
        ),
        envs = [
            "DG_JIT_CPP_STANDARD=20",
            "RTP_LLM_STREAM_ASYNC=1",
            "RTP_LLM_DROP_BROAD_SYNC=1",
            "RTP_LLM_DEVICE_INPUT=1",
        ],
        test_envs = {
            "FASTSAFETENSORS_CONFIG_JSON": _LONGCAT_FASTSAFETENSORS_CONFIG_JSON,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "RTP_TEST_WATCHDOG_SECONDS": "6600",
        },
        sleep_time_qr = 0,
        gpu_type = ["SM103_CU13"],
        tags = ["community", "longcat", "model_contract"],
    )

    native.test_suite(
        name = "smoke_community_longcat",
        tags = ["manual", "community"],
        tests = [
            ":longcat_2_5_dp8_ep8_mtp_sm103",
        ],
    )

    # ------------------------------------------------------------------------
    # Hy4-Flash (DP4+EP4 + DFly + VL)
    # ------------------------------------------------------------------------
    smoke_test(
        name = "hy4flash_dp4_ep4_dfly_sm103",
        task_info = "data/model/hy4flash/q_r_hy4flash_dp4_ep4_dfly_sm103.json",
        smoke_args = (
            "--tp_size 1 --dp_size 4 --ep_size 4 --world_size 4 --act_type BF16 "
            + "--use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 "
            + "--seq_size_per_block 128 --max_seq_len 16384 --max_context_batch_size 4 "
            + "--concurrency_limit 8 --frontend_server_count 1 "
            + "--reuse_cache 1 --enable_device_cache 1 --enable_memory_cache 0 --enable_remote_cache 0 "
            + "--load_method fastsafetensors --reserver_runtime_mem_mb 24576 "
            + "--kv_cache_mem_mb 16384 --enable_cuda_graph 1 --decode_capture_config 1,2,4 --warm_up 0 "
            + "--startup_health_check_timeout 3600 "
            + "--sp_type dspark --sp_model_type hy_v4_flash_dfly "
            + "--sp_checkpoint_path "
            + _HY4_FLASH_CKPT
            + " --sp_act_type BF16 --gen_num_per_cycle 5"
        ),
        envs = [
            "RTP_LLM_STREAM_ASYNC=1",
            "RTP_LLM_DROP_BROAD_SYNC=1",
            "RTP_LLM_DEVICE_INPUT=1",
        ],
        test_envs = {
            "FASTSAFETENSORS_CONFIG_JSON": _FASTSAFETENSORS_CONFIG_JSON,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "RTP_TEST_WATCHDOG_SECONDS": "5400",
        },
        data = _HY4_MEDIA,
        sleep_time_qr = 0,
        gpu_type = ["SM103_CU13"],
        tags = ["community", "hy4flash_cuda13", "model_contract", "dp_contract", "mm_contract", "graph_contract"],
    )

    native.test_suite(
        name = "smoke_community_hy4flash",
        tags = ["manual", "community"],
        tests = [
            ":hy4flash_dp4_ep4_dfly_sm103",
        ],
    )

    # ------------------------------------------------------------------------
    # Inkling-2-Mini (DP4+EP4 + DSpark)
    # ------------------------------------------------------------------------
    inkling2_common = (
        "--act_type BF16 --load_method auto "
        + "--use_all_gather 1 --use_deepep_moe 0 --use_deepep_low_latency 0 "
        + "--max_seq_len 8192 --seq_size_per_block 64 "
        + "--reserver_runtime_mem_mb 16384 --kv_cache_mem_mb 16384 "
        + "--reuse_cache 1 --enable_device_cache 1 --enable_memory_cache 0 --enable_remote_cache 0 "
        + "--frontend_server_count 1 --concurrency_limit 8 --max_context_batch_size 4 "
        + "--warm_up 0 --startup_health_check_timeout 3600 "
        + "--sp_type dspark --sp_model_type inkling2_loop_mtp "
        + "--sp_checkpoint_path "
        + _INKLING2_MINI_CKPT
        + " --sp_act_type BF16 --gen_num_per_cycle 7"
    )
    smoke_test(
        name = "inkling2_mini_dp4_ep4_dspark_sm103",
        task_info = "data/model/inkling2/q_r_inkling2_mini_dp4_ep4_dspark_sm103.json",
        smoke_args = (
            "--tp_size 1 --dp_size 4 --ep_size 4 --world_size 4 "
            + "--enable_cuda_graph 1 --decode_capture_config 1,2,4 "
            + inkling2_common
        ),
        envs = [
            "RTP_LLM_STREAM_ASYNC=1",
            "RTP_LLM_DROP_BROAD_SYNC=1",
            "RTP_LLM_DEVICE_INPUT=1",
        ],
        test_envs = {
            "FASTSAFETENSORS_CONFIG_JSON": _FASTSAFETENSORS_CONFIG_JSON,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "RTP_TEST_WATCHDOG_SECONDS": "5400",
        },
        sleep_time_qr = 0,
        gpu_type = ["SM103_CU13"],
        tags = ["community", "inkling2", "model_contract", "dp_contract"],
    )

    native.test_suite(
        name = "smoke_community_inkling2",
        tags = ["manual", "community"],
        tests = [
            ":inkling2_mini_dp4_ep4_dspark_sm103",
        ],
    )

    # ------------------------------------------------------------------------
    # Top-level Aggregate
    # ------------------------------------------------------------------------
    native.test_suite(
        name = "smoke_community",
        tags = ["manual", "community"],
        tests = [
            ":smoke_community_ernie55",
            ":smoke_community_longcat",
            ":smoke_community_hy4flash",
            ":smoke_community_inkling2",
        ],
    )
