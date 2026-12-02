"""TPU E2E smoke test suites wired through the native smoke_test() macro."""

load(":defs.bzl", "smoke_test")

_TPU_COMMON_DATA = ["//rtp_llm/tpu:engine_test_data", "//rtp_llm:rtp_llm_package_libs"]
_Q35_VIT_LLM_WCFG = (
    '{"stage_device_rotate":false,"gmm_rhs_pre":true,"layer_jit":true,"prefill_parallel_mode":"cp_ep",' +
    '"decode_parallel_mode":"dp_ep","cp_size":4,"dp_size":4,"ep_size":4,"kv_pool_layout":"page_sharded",' +
    '"pools":{"gdn_state":{"slots":8},"full_attn_kv":{"num_blocks":256,"page_size":128}},' +
    '"decode_buckets":[1,2,4],"prefill_token_buckets":[64,256,512],"reuse_cache":true}'
)
_Q35_PD_CORE = (
    '"stage_device_rotate":false,"gmm_rhs_pre":true,"layer_jit":true,"decode_buckets":[1,2],' +
    '"prefill_token_buckets":[64],"enable_cuda_graph":true,"aot_dispatch":true,' +
    '"pools":{"gdn_state":{"slots":8},"full_attn_kv":{"num_blocks":64,"page_size":128}}'
)
_Q35_PD_P_WCFG = "{" + _Q35_PD_CORE + ',"device_indices":[0,1,2,3],"device_index":0,"pd_role":"prefill"}'
_Q35_PD_D_WCFG = "{" + _Q35_PD_CORE + ',"device_indices":[4,5,6,7],"device_index":0,"pd_role":"decode","async_max_in_flight":2,"async_token_subst":true}'
_Q35_PD_ECFG = '{"decode_jit":1,"async_forward":"1","enable_cuda_graph":true}'
def _q38_pd_core(gen_num_per_cycle = 2, reuse_cache = False):
    parts = [
        '"segment_jit":true,"segment_rs":4,"segment_rs_ep":true,"prefill_parallel_mode":"cp_ep"',
        '"decode_parallel_mode":"dp_ep","cp_size":4,"dp_size":4,"ep_size":4,"kv_pool_layout":"page_sharded"',
        '"qsa_selected":false,"verify_weights":false,"prefill_chunk":16,"decode_buckets":[1,2]',
        '"prefill_token_buckets":[64],"gen_num_per_cycle":%d,"enable_cuda_graph":true,"aot_dispatch":true' % gen_num_per_cycle,
        '"mtp_num_blocks":64,"mtp_jit":true,"mtp_dp_ep":true,"pools":{"gdn_state":{"slots":8},"qsa_kv":{"num_blocks":64,"page_size":128},"indexer_k":{"num_blocks":64},"ple_conv":{"slots":8},"draft_kv":{"num_blocks":64}}',
    ]
    if reuse_cache:
        parts.append('"reuse_cache":true')
    return ",".join(parts)

_Q38_PD_P_WCFG = "{" + _q38_pd_core(gen_num_per_cycle = 2) + ',"device_indices":[0,1,2,3],"device_index":0,"pd_role":"prefill","ple_placement":"cpu"}'
_Q38_PD_D_WCFG = "{" + _q38_pd_core(gen_num_per_cycle = 2) + ',"device_indices":[4,5,6,7],"device_index":0,"pd_role":"decode","ple_placement":"tpu","async_max_in_flight":2,"async_token_subst":true}'
_Q38_EPD_P_WCFG = "{" + _q38_pd_core(gen_num_per_cycle = 5, reuse_cache = True) + ',"device_indices":[0,1,2,3],"device_index":0,"pd_role":"prefill","ple_placement":"cpu"}'
_Q38_EPD_D_WCFG = "{" + _q38_pd_core(gen_num_per_cycle = 5, reuse_cache = True) + ',"device_indices":[4,5,6,7],"device_index":0,"pd_role":"decode","ple_placement":"tpu","async_max_in_flight":2,"async_token_subst":true}'
_Q38_PD_ECFG = '{"async_forward":"1","pd_spec_draft":true,"enable_cuda_graph":true}'
_Q35_PD_FLAGS = (
    "--act_type BF16 --seq_size_per_block 128 --test_block_num 64 --max_seq_len 8064 " +
    "--tp_size 1 --world_size 1 --concurrency_limit 2 --warm_up 0 --use_local 1 --cache_store_rdma_mode 0 --load_cache_timeout_ms 120000"
)
_Q38_PD_FLAGS = (
    "--act_type BF16 --seq_size_per_block 128 --test_block_num 8 --max_seq_len 1024 " +
    "--tp_size 1 --world_size 1 --concurrency_limit 2 --warm_up 0 --use_local 1 --cache_store_rdma_mode 0 --load_cache_timeout_ms 120000 " +
    "--sp_type mtp --sp_model_type qwen_4_exp_tpu_mtp --sp_quantization fp8 --gen_num_per_cycle 2 --sp_checkpoint_path __TPU_MODEL_DIR__"
)
_Q38_EPD_FLAGS = (
    "--act_type BF16 --seq_size_per_block 128 --test_block_num 64 --max_seq_len 4096 --reuse_cache 1 " +
    "--tp_size 1 --world_size 1 --concurrency_limit 2 --warm_up 0 --use_local 1 --cache_store_rdma_mode 0 --load_cache_timeout_ms 120000 " +
    "--sp_type mtp --sp_model_type qwen_4_exp_tpu_mtp --sp_quantization fp8 --gen_num_per_cycle 5 --sp_checkpoint_path __TPU_MODEL_DIR__"
)

def tpu_suites():
    """Register TPU Tv7x E2E smoke targets and suites."""
    qwen35_vit = smoke_test(
        name = "qwen35_35b_vit_sep_e2e_remote_test",
        task_info = "data/model/qwen_3_5_tpu/qwen35_35b_full_feature.json",
        smoke_args = {
            "vit": "--act_type BF16 --role_type VIT --vit_separation 1 --vit_server_count 1 --tp_size 1 --world_size 1 --warm_up 0",
            "llm": (
                "--act_type BF16 --seq_size_per_block 128 --test_block_num 64 --max_seq_len 4096 " +
                "--tp_size 1 --world_size 1 --concurrency_limit 4 --warm_up 0 --frontend_server_count 1 " +
                "--grammar_admission_sandbox_pool_size 1 --reuse_cache 1 --pdfusion_scheduler_mode mixed --vit_separation 2"
            ),
        },
        envs = {"vit": [], "llm": ['TPU_ENGINE_CONFIG={"async_forward":"1"}', "TPU_WORKER_INIT_CONFIG=" + _Q35_VIT_LLM_WCFG]},
        data = _TPU_COMMON_DATA + ["//rtp_llm/test/smoke:qwen_vl_test_image"],
        gpu_type = ["Tv7x"],
        tags = ["tpu"],
        test_envs = {"TPU_E2E_HOST_PY310": "1", "TPU_SMOKE_MODEL_ID": "qwen35-35b-fp8"},
    )
    qwen35_pd = smoke_test(
        name = "qwen35_35b_pd_e2e_remote_test",
        task_info = "data/model/qwen_3_5_tpu/qwen35_moe_pd.json",
        smoke_args = {"prefill": "--role_type PREFILL " + _Q35_PD_FLAGS, "decode": "--role_type DECODE " + _Q35_PD_FLAGS},
        envs = {
            "prefill": ["TPU_ENGINE_CONFIG=" + _Q35_PD_ECFG, "TPU_WORKER_INIT_CONFIG=" + _Q35_PD_P_WCFG],
            "decode": ["TPU_ENGINE_CONFIG=" + _Q35_PD_ECFG, "TPU_WORKER_INIT_CONFIG=" + _Q35_PD_D_WCFG],
        },
        data = _TPU_COMMON_DATA,
        gpu_type = ["Tv7x"],
        tags = ["tpu"],
        test_envs = {"TPU_E2E_HOST_PY310": "1", "SMOKE_TPU_MULTI_PORT_WORKERS": "1", "TPU_SMOKE_MODEL_ID": "qwen35-35b-fp8"},
    )
    qwen38_pd = smoke_test(
        name = "qwen38_pd_trio_e2e_remote_test",
        task_info = "data/model/qwen_4_exp_tpu/cpep_dpep_pd.json",
        smoke_args = {"prefill": "--role_type PREFILL " + _Q38_PD_FLAGS, "decode": "--role_type DECODE " + _Q38_PD_FLAGS},
        envs = {
            "prefill": ["TPU_ENGINE_CONFIG=" + _Q38_PD_ECFG, "TPU_WORKER_INIT_CONFIG=" + _Q38_PD_P_WCFG],
            "decode": ["TPU_ENGINE_CONFIG=" + _Q38_PD_ECFG, "TPU_WORKER_INIT_CONFIG=" + _Q38_PD_D_WCFG],
        },
        data = _TPU_COMMON_DATA,
        gpu_type = ["Tv7x"],
        tags = ["tpu"],
        test_envs = {
            "TPU_E2E_HOST_PY310": "1",
            "SMOKE_TPU_MULTI_PORT_WORKERS": "1",
            "SMOKE_CHECK_PLE_PLACEMENT": "1",
            "TPU_SMOKE_MODEL_ID": "qwen38-flash-fp8",
        },
    )
    qwen38_epd = smoke_test(
        name = "qwen38_epd_trio",
        task_info = "data/model/qwen_4_exp_tpu/cpep_dpep_epd.json",
        smoke_args = {
            "vit": "--model_type qwen4_vit --act_type BF16 --role_type VIT --vit_separation 1 --vit_server_count 1 --tp_size 1 --world_size 1 --warm_up 0",
            "prefill": "--role_type PREFILL --vit_separation 2 " + _Q38_EPD_FLAGS,
            "decode": "--role_type DECODE " + _Q38_EPD_FLAGS,
        },
        envs = {
            "vit": ["ROLE_TYPE=VIT", "VIT_SEPARATION=1", "MODEL_TYPE=qwen4_vit"],
            "prefill": ["TPU_ENGINE_CONFIG=" + _Q38_PD_ECFG, "TPU_WORKER_INIT_CONFIG=" + _Q38_EPD_P_WCFG],
            "decode": ["TPU_ENGINE_CONFIG=" + _Q38_PD_ECFG, "TPU_WORKER_INIT_CONFIG=" + _Q38_EPD_D_WCFG],
        },
        data = _TPU_COMMON_DATA + ["//rtp_llm/test/smoke:qwen_vl_test_image"],
        gpu_type = ["Tv7x"],
        tags = ["tpu"],
        test_envs = {
            "TPU_E2E_HOST_PY310": "1",
            "SMOKE_TPU_MULTI_PORT_WORKERS": "1",
            "SMOKE_CHECK_PLE_PLACEMENT": "1",
            "TPU_SMOKE_MODEL_ID": "qwen38-flash-fp8",
        },
    )
    native.test_suite(name = "tpu_e2e_smoke_suite", tags = ["manual"], tests = [qwen35_vit, qwen35_pd, qwen38_pd])
    native.test_suite(name = "smoke_tpu", tags = ["manual"], tests = [":tpu_e2e_smoke_suite", qwen38_epd])
