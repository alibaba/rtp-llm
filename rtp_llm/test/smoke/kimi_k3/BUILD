load("//rtp_llm/test/smoke:defs.bzl", "custom_smoke_test")
load("@arch_config//:arch_select.bzl", "cuda13_x86_test_gpu")

package(default_visibility = ["//visibility:public"])

custom_smoke_test(
    name = "kimi_k31_single",
    main = "kimi_k31_single_test.py",
    gpu_type = [cuda13_x86_test_gpu()],
    smoke_args = " ".join([
        "--role_type PDFUSION --tp_size 8 --dp_size 1 --ep_size 8 --world_size 8 --local_world_size 8",
        "--frontend_server_count 1 --load_method fastsafetensors --act_type BF16",
        "--quantization KIMI_K31_NVFP4 --moe_strategy mega_moe_se",
        "--sp_type mtp --sp_model_type kimi_k31_mtp --sp_act_type BF16 --gen_num_per_cycle 3",
        "--max_seq_len 2097152 --max_batch_tokens_size 262144 --max_batch_tokens_without_cache 65536 --prefill_chunk_size 65536",
        "--max_context_batch_size 16 --concurrency_limit 64 --warm_up 0 --model_warm_up 0",
        "--enable_cuda_graph 1 --decode_capture_config 1,2,4,8,16,32,64 --enable_linear_replay 1",
        # K3.1 uses local PageRR cache sharding in PDFUSION.
        "--prefill_cp_kv_cache_sharded 1",
        "--fp8_kv_cache 1 --seq_size_per_block 4096 --kernel_seq_size_per_block 128 --ssm_state_dtype fp32",
        "--reuse_cache 1 --enable_device_cache 1 --enable_memory_cache 1 --memory_cache_size_mb 32768 --enable_remote_cache 0 --cache_store_rdma_mode 0",
        # Reserve room for long-context indexer scoring and the draft KV projection.
        "--prefill_kv_workspace_budget_bytes 6442450944 --reserver_runtime_mem_mb 26624 --backend_post_frontend_drain_seconds 10",
    ]),
    test_envs = {
        # SM103 can fail on the first BS64 Graph replay with NCCL graph registration.
        "NCCL_GRAPH_REGISTER": "0",
        "RTP_LLM_DEVICE_INPUT": "1",
        "RTP_LLM_DROP_BROAD_SYNC": "1",
        "RTP_LLM_MTP_ASYNC_PREPARE": "1",
        "RTP_LLM_MTP_ASYNC_DEVICE_STATE": "1",
        "RTP_LLM_STREAM_ASYNC": "1",
        "RTP_TEST_WATCHDOG_SECONDS": "7200",
        "THINK_START_TAG": "<|open|>think<|sep|>",
        "THINK_END_TAG": "<|close|>think<|sep|><|open|>response<|sep|>",
    },
    deps = [
        "//rtp_llm:sdk",
    ] + select({
        "@//:using_cuda13_x86": ["//rtp_llm:fastsafetensors", "//rtp_llm:fast-safetensors"],
        "//conditions:default": [],
    }),
)

custom_smoke_test(
    name = "kimi_k31_decode_perf",
    main = "kimi_k31_decode_perf_test.py",
    gpu_type = [cuda13_x86_test_gpu()],
    smoke_args = " ".join([
        "--role_type DECODE --tp_size 8 --dp_size 1 --ep_size 8 --world_size 8 --local_world_size 8",
        "--frontend_server_count 1 --load_method fastsafetensors --act_type BF16",
        "--quantization KIMI_K31_NVFP4 --moe_strategy mega_moe_se --fake_balance_expert 1",
        "--sp_type mtp --sp_model_type kimi_k31_mtp --sp_act_type BF16 --gen_num_per_cycle 3",
        "--use_batch_decode_scheduler 1 --batch_decode_scheduler_batch_size 1 --batch_decode_scheduler_warmup_type 0",
        "--max_seq_len 65536 --max_batch_tokens_size 65536 --max_batch_tokens_without_cache 65536 --prefill_chunk_size 0",
        "--max_context_batch_size 64 --concurrency_limit 64 --warm_up 0 --model_warm_up 0",
        "--enable_cuda_graph 1 --decode_capture_config 1,2,4,8,16,32,64 --enable_linear_replay 1",
        "--prefill_cp_kv_cache_sharded 1",
        "--fp8_kv_cache 1 --seq_size_per_block 4096 --kernel_seq_size_per_block 128 --ssm_state_dtype fp32",
        "--reuse_cache 0 --enable_device_cache 1 --enable_memory_cache 0 --enable_remote_cache 0 --cache_store_rdma_mode 0",
        "--prefill_kv_workspace_budget_bytes 536870912 --reserver_runtime_mem_mb 14336 --backend_post_frontend_drain_seconds 10",
    ]),
    test_envs = {
        "NCCL_GRAPH_REGISTER": "0",
        "RTP_LLM_DEVICE_INPUT": "1",
        "RTP_LLM_DROP_BROAD_SYNC": "1",
        "RTP_LLM_MTP_ASYNC_PREPARE": "1",
        "RTP_LLM_MTP_ASYNC_DEVICE_STATE": "1",
        "RTP_LLM_STREAM_ASYNC": "1",
        "RTP_TEST_WATCHDOG_SECONDS": "7200",
        "K31_DECODE_BS": "32",
        "K31_DECODE_KV_LEN": "50000",
    },
    deps = [
        "//rtp_llm:sdk",
    ] + select({
        "@//:using_cuda13_x86": ["//rtp_llm:fastsafetensors", "//rtp_llm:fast-safetensors"],
        "//conditions:default": [],
    }),
)

custom_smoke_test(
    name = "kimi_k31_prefill_perf",
    main = "kimi_k31_prefill_perf_test.py",
    gpu_type = [cuda13_x86_test_gpu()],
    smoke_args = " ".join([
        "--role_type PREFILL --tp_size 8 --dp_size 1 --ep_size 8 --world_size 8 --local_world_size 8",
        "--frontend_server_count 1 --load_method fastsafetensors --act_type BF16",
        "--quantization KIMI_K31_NVFP4 --moe_strategy mega_moe_se --fake_balance_expert 1",
        "--sp_type mtp --sp_model_type kimi_k31_mtp --sp_act_type BF16 --gen_num_per_cycle 3",
        "--cp_rotate_method ALL_GATHER --prefill_cp_kv_cache_sharded 1",
        "--use_batch_decode_scheduler 1 --batch_decode_scheduler_batch_size 1 --batch_decode_scheduler_warmup_type 1",
        "--max_seq_len 73728 --max_batch_tokens_size 73728 --max_batch_tokens_without_cache 73728 --prefill_chunk_size 0",
        "--max_context_batch_size 1 --concurrency_limit 1 --warm_up 0 --model_warm_up 0",
        "--enable_cuda_graph 0 --enable_linear_replay 1",
        "--fp8_kv_cache 1 --seq_size_per_block 4096 --kernel_seq_size_per_block 128 --ssm_state_dtype fp32",
        "--reuse_cache 0 --enable_device_cache 1 --enable_memory_cache 0 --enable_remote_cache 0 --cache_store_rdma_mode 0",
        "--prefill_kv_workspace_budget_bytes 6442450944 --reserver_runtime_mem_mb 26624 --backend_post_frontend_drain_seconds 10",
    ]),
    test_envs = {
        "NCCL_GRAPH_REGISTER": "0",
        "RTP_LLM_DEVICE_INPUT": "1",
        "RTP_LLM_DROP_BROAD_SYNC": "1",
        "RTP_LLM_MTP_ASYNC_PREPARE": "1",
        "RTP_LLM_MTP_ASYNC_DEVICE_STATE": "1",
        "RTP_LLM_STREAM_ASYNC": "1",
        "RTP_TEST_WATCHDOG_SECONDS": "7200",
        "K31_PREFILL_BS": "1",
        "K31_PREFILL_LEN": "71680",
        "K31_PREFILL_WARMUP_ROUNDS": "2",
        "K31_PREFILL_PROFILE_STEPS": "10",
    },
    deps = [
        "//rtp_llm:sdk",
    ] + select({
        "@//:using_cuda13_x86": ["//rtp_llm:fastsafetensors", "//rtp_llm:fast-safetensors"],
        "//conditions:default": [],
    }),
)
