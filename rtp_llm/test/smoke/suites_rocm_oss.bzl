load("//rtp_llm/test/smoke:defs.bzl", "shared_smoke_test", "smoke_test")

def rocm_oss_suites():
    # ROCm (AMD MI308X) — INDEPENDENT suite tree, all cases prefixed with `rocm_`
    # ============================================================================

    # ROCm basic framework features
    native.test_suite(
        name = "smoke_rocm_basic",
        tests = [
            smoke_test(
                name="rocm_basic_cache_reuse",
                task_info="data/model/qwen2/q_r_reuse.json",
                smoke_args="--reuse_cache 1 --seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_basic_batch_cache_reuse",
                task_info="data/model/qwen3/q_r_308x_batch_cache.json",
                smoke_args="--reuse_cache 1 --enable_cuda_graph 1 --seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_basic_beam_search_tp2",
                task_info="data/model/qwen25/bs_q_r_mi308x.json",
                smoke_args="--tp_size 2 --warm_up 0 --seq_size_per_block 16 --use_asm_pa 0 --use_aiter_pa 1 --disable_flashinfer_native 1 --act_type BF16",
                gpu_type=["MI308X-ROCM7"],
            ),
            # Cover every production generation-prefill bucket, including the
            # >512-token Triton 3D path.
            smoke_test(
                name="rocm_basic_qwen25_generation_prefill_cuda_graph",
                task_info="data/model/qwen25/q_r_generation_prefill_cuda_graph_mi308x.json",
                smoke_args="--warm_up 0 --act_type BF16 --seq_size_per_block 16 --test_block_num 1000 --concurrency_limit 5 --max_context_batch_size 5 --reuse_cache 0 --use_aiter_pa 1 --use_asm_pa 1 --use_triton_pa 1 --disable_flashinfer_native 1 --enable_cuda_graph 1 --enable_cuda_graph_debug_mode 1 --decode_capture_config '1' --generation_prefill_cuda_graph_max_requests 5 --generation_prefill_capture_config '64,128,256,384,512,768,1024'",
                # The golden includes a two-request prompt batch, compares the
                # generated output with the eager baseline, and requires every
                # eligible response to report replayed.
                gpu_type=["MI308X-ROCM7"],
            ),
        ],
    )


    # ROCm Dense (Qwen3 dense — covered cases removed; ptpc 32B kept pending smaller-model swap)
    native.test_suite(
        name = "smoke_rocm_dense",
        tests = [
            smoke_test(
                name="rocm_dense_qwen3_8b_hipgraph_tp2",
                task_info="data/model/qwen3/q_r_new_model_py.json",
                smoke_args="--use_swizzleA 1 --use_asm_pa 1 --disable_flashinfer_native 1 --warm_up 0 --use_aiter_pa 1 --seq_size_per_block 16 --act_type BF16 --test_block_num 1000 --reserver_runtime_mem_mb 70000 --enable_cuda_graph 1 --enable_cuda_graph_debug_mode 1 --decode_capture_config '1,2,3,4,5,6,7,8' --tp_size 2 --world_size 2",
                gpu_type=["MI308X-ROCM7"]
            ),
            # Simplified from Qwen3-32B-FP8-Dynamic → Qwen3-8B; result placeholder, needs rewrite_smoke regen on MI308X
            smoke_test(
                name="rocm_dense_qwen3_8b_ptpc",
                task_info="data/model/qwen3/ptpc_q_r_8b.json",
                smoke_args="--quantization FP8_PER_CHANNEL_COMPRESSED --use_swizzleA 1 --use_asm_pa 1 --disable_flashinfer_native 1 --warm_up 0 --use_aiter_pa 1 --seq_size_per_block 16 --act_type BF16 --test_block_num 1000 --reserver_runtime_mem_mb 70000",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_dense_qwen3_8b_ptpc_fp8kv_asm_pa",
                task_info="data/model/qwen3/ptpc_q_r_8b.json",
                smoke_args="--quantization FP8_PER_CHANNEL_COMPRESSED --use_swizzleA 1 --use_asm_pa 1 --fp8_kv_cache 1 --enable_cuda_graph 1 --warm_up 1 --act_type BF16 --reserver_runtime_mem_mb 70000 --test_block_num 1000",
                gpu_type=["MI308X-ROCM7"],
            ),
            # With FP8 KV and a 16-token kernel page, vectorized and linear V have
            # identical byte offsets, so the NonAsm pair needs no Triton fallback.
            smoke_test(
                name="rocm_dense_qwen3_8b_ptpc_fp8kv_no_asm_pa",
                task_info="data/model/qwen3/ptpc_q_r_8b.json",
                smoke_args="--quantization FP8_PER_CHANNEL_COMPRESSED --use_swizzleA 1 --use_asm_pa 0 --fp8_kv_cache 1 --seq_size_per_block 16 --enable_cuda_graph 1 --warm_up 1 --act_type BF16 --reserver_runtime_mem_mb 70000 --test_block_num 1000",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_dense_qwen3_8b_ptpc_no_asm_pa",
                task_info="data/model/qwen3/ptpc_q_r_8b.json",
                smoke_args="--quantization FP8_PER_CHANNEL_COMPRESSED --use_swizzleA 1 --use_asm_pa 0 --disable_flashinfer_native 1 --warm_up 0 --use_aiter_pa 1 --seq_size_per_block 16 --act_type BF16 --test_block_num 1000 --reserver_runtime_mem_mb 70000",
                gpu_type=["MI308X-ROCM7"],
            ),
        ],
    )


    # ROCm MoE (Qwen3-30B MoE)
    native.test_suite(
        name = "smoke_rocm_moe",
        tests = [
            smoke_test(
                name="rocm_moe_qwen3_30b_basic",
                task_info="data/model/qwen3_moe/q_r_30b_amd_py.json",
                smoke_args="--quantization FP8_PER_CHANNEL_COMPRESSED --use_asm_pa 1 --act_type BF16 --reserver_runtime_mem_mb 51200 --tp_size 1 --world_size 1 --ep_size 1",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_moe_qwen3_30b_tp2",
                task_info="data/model/qwen3_moe/q_r_30b_amd_py_tp2.json",
                smoke_args="--quantization FP8_PER_CHANNEL_COMPRESSED --use_asm_pa 1 --act_type BF16 --reserver_runtime_mem_mb 51200 --tp_size 2 --world_size 2 --ep_size 1",
                gpu_type=["MI308X-ROCM7"],
            ),
        ],
    )

    # Minimal Qwen3.5 coverage for interleaved MRoPE CUDA Graph replay.
    native.test_suite(
        name = "smoke_rocm_qwen35_mrope_cg",
        tests = [
            # Aiter prefill and Triton decode share the vectorized-V pair even
            # when the standalone ASM flag is off.
            smoke_test(
                name="rocm_qwen35_bf16_mrope_cg",
                task_info="data/model/qwen35/qwen35_bf16_rocm.json",
                smoke_args="--warm_up 0 --act_type BF16 --seq_size_per_block 1024 --kernel_seq_size_per_block 16 --test_block_num 512 --max_seq_len 409600 --tp_size 1 --world_size 1 --use_asm_pa 0 --use_aiter_pa 1 --use_triton_pa 1 --reserver_runtime_mem_mb 40480 --enable_cuda_graph 1 --enable_cuda_graph_debug_mode 1 --decode_capture_config '1,2,3,4' --reuse_cache 1",
                gpu_type=["MI308X-ROCM7"],
            ),
            # use_asm_pa 1 keeps the vectorized-V pair (ASM prefill + TritonVectorized
            # decode) under end-to-end CUDA Graph coverage.
            smoke_test(
                name="rocm_qwen35_bf16_mrope_cg_asm_pa",
                task_info="data/model/qwen35/qwen35_bf16_rocm.json",
                smoke_args="--warm_up 0 --act_type BF16 --seq_size_per_block 1024 --kernel_seq_size_per_block 16 --test_block_num 512 --max_seq_len 409600 --tp_size 1 --world_size 1 --use_asm_pa 1 --use_aiter_pa 1 --use_triton_pa 1 --reserver_runtime_mem_mb 40480 --enable_cuda_graph 1 --enable_cuda_graph_debug_mode 1 --decode_capture_config '1,2,3,4' --reuse_cache 1",
                gpu_type=["MI308X-ROCM7"],
            ),
        ],
    )

    # Manual plugin smoke: ATOM is an external source dependency, so the
    # runner must receive its source directory through --test_env=PYTHONPATH.
    # Do not add this suite to maga_model_smoke until ATOM and the checkpoint
    # are provisioned in the ROCm CI environment.
    native.test_suite(
        name = "smoke_rocm_atom_qwen38",
        tests = [
            smoke_test(
                name = "rocm_atom_qwen38_ptpc_fp8_tp2_cg",
                task_info = "data/model/qwen38/atom_qwen38_ptpc_fp8_tp2.json",
                smoke_args = "--external_model_packages atom.plugin.rtpllm.models --tp_size 2 --ep_size 2 --dp_size 1 --act_type BF16 --seq_size_per_block 64 --max_seq_len 8192 --concurrency_limit 8 --kv_cache_mem_mb 24000 --think_mode enabled --enable_cuda_graph 1",
                gpu_type = ["MI308X-ROCM7"],
            ),
            smoke_test(
                name = "rocm_atom_qwen38_ptpc_fp8_tp1_vision_cg",
                task_info = "data/model/qwen38/atom_qwen38_ptpc_fp8_vision.json",
                smoke_args = "--external_model_packages atom.plugin.rtpllm.models --tp_size 1 --ep_size 1 --dp_size 1 --act_type BF16 --seq_size_per_block 64 --max_seq_len 8192 --concurrency_limit 2 --max_batch_tokens_size 2048 --max_batch_tokens_without_cache 2048 --kv_cache_mem_mb 2048 --think_mode enabled --enable_cuda_graph 1 --decode_capture_config 1,2",
                gpu_type = ["MI308X-ROCM7"],
            ),
            smoke_test(
                name = "rocm_atom_qwen38_ptpc_fp8_tp2_vision_cg",
                task_info = "data/model/qwen38/atom_qwen38_ptpc_fp8_vision.json",
                smoke_args = "--external_model_packages atom.plugin.rtpllm.models --tp_size 2 --ep_size 2 --dp_size 1 --act_type BF16 --seq_size_per_block 64 --max_seq_len 8192 --concurrency_limit 8 --kv_cache_mem_mb 24000 --think_mode enabled --enable_cuda_graph 1",
                gpu_type = ["MI308X-ROCM7"],
            ),
            smoke_test(
                name = "rocm_atom_qwen38_ptpc_fp8_tp2_mtp_cg",
                task_info = "data/model/qwen38/atom_qwen38_ptpc_fp8_tp2_mtp.json",
                smoke_args = "--external_model_packages atom.plugin.rtpllm.models --tp_size 2 --ep_size 2 --dp_size 1 --act_type BF16 --seq_size_per_block 64 --max_seq_len 8192 --concurrency_limit 8 --kv_cache_mem_mb 24000 --think_mode enabled --enable_cuda_graph 1 --sp_type mtp --sp_model_type atom_qwen4_exp_mtp --sp_checkpoint_path /mnt/nas1/hf/Qwen3.8-Flash-Next-PTPC-FP8 --gen_num_per_cycle 1",
                gpu_type = ["MI308X-ROCM7"],
            ),
        ],
    )

    # ROCm Qwen3.6 dense MTP: TP1 PD separation with decode CUDA Graph.
    # Keep this suite standalone until Qwen3.6-27B is provisioned on the shared
    # ROCm CI workers; run it directly on an MI308X host with that checkpoint.
    # The fixture intentionally mixes short/long prompts and repeats the long
    # prompt with reuse_cache enabled so both the fresh and reused KV paths are
    # exercised while gen_num_per_cycle=3 checks the requested MTP step.
    native.test_suite(
        name = "smoke_rocm_qwen35_mtp",
        tests = [
            smoke_test(
                name="rocm_qwen35_dense_mtp_pd_fp8_tp1_step3_cg",
                task_info="data/model/qwen3_next/qwen35_dense_fp8_tp1_mtp_pd.json",
                smoke_args={
                    "prefill": "--load_cache_timeout_ms 120000 --warm_up 0 --act_type BF16 --seq_size_per_block 1024 --kernel_seq_size_per_block 16 --test_block_num 64 --max_seq_len 12800 --tp_size 1 --world_size 1 --ep_size 1 --reuse_cache 1 --use_asm_pa 1 --use_aiter_pa 1 --use_triton_pa 1 --reserver_runtime_mem_mb 40480 --quantization FP8_PER_CHANNEL_COMPRESSED --use_swizzleA 1 --sp_model_type qwen35_dense_mtp --gen_num_per_cycle 3 --sp_type eagle --sp_checkpoint_path /mnt/nas1/hf/Qwen3.6-27B --sp_act_type bf16 --cache_store_rdma_mode 0 --use_local 1 --role_type PREFILL",
                    "decode": "--load_cache_timeout_ms 120000 --warm_up 0 --act_type BF16 --seq_size_per_block 1024 --kernel_seq_size_per_block 16 --test_block_num 64 --max_seq_len 12800 --tp_size 1 --world_size 1 --ep_size 1 --reuse_cache 1 --use_asm_pa 1 --use_aiter_pa 1 --use_triton_pa 1 --reserver_runtime_mem_mb 40480 --quantization FP8_PER_CHANNEL_COMPRESSED --use_swizzleA 1 --sp_model_type qwen35_dense_mtp --gen_num_per_cycle 3 --sp_type eagle --sp_checkpoint_path /mnt/nas1/hf/Qwen3.6-27B --sp_act_type bf16 --cache_store_rdma_mode 0 --use_local 1 --role_type DECODE --concurrency_limit 4 --enable_cuda_graph 1 --enable_cuda_graph_debug_mode 1 --decode_capture_config '1,2,3,4'",
                },
                gpu_type=["MI308X-ROCM7"],
            ),
        ],
    )


    # ROCm Eagle (Qwen2-14B + draft)
    native.test_suite(
        name = "smoke_rocm_eagle",
        tests = [
            smoke_test(
                name="rocm_eagle_qwen2_14b",
                task_info="data/model/qwen2_14b/q_r_mtp_rocm.json",
                smoke_args="--max_seq_len 16384 --tp_size 1 --use_asm_pa 1 --sp_type eagle --gen_num_per_cycle 4 --warm_up 0 --act_type BF16 --sp_model_type qwen_2-mtp --sp_checkpoint_path /mnt/nas1/mtp_reg/qwen2_14b_draft/ --reserver_runtime_mem_mb 4002",
                gpu_type=["MI308X-ROCM7"]
            ),
            smoke_test(
                name="rocm_eagle_qwen2_14b_cudagraph",
                task_info="data/model/qwen2_14b/q_r_mtp_rocm_cudagraph.json",
                smoke_args="--max_seq_len 32768 --tp_size 2 --world_size 2 --dp_size 1 --use_asm_pa 1 --use_aiter_pa 1 --use_swizzleA 1 --sp_type eagle --gen_num_per_cycle 3 --warm_up 1 --act_type BF16 --sp_act_type bf16 --sp_model_type qwen_2-mtp --sp_checkpoint_path /mnt/nas1/mtp_reg/qwen2_14b_draft/ --reserver_runtime_mem_mb 8192 --seq_size_per_block 16 --reuse_cache 1 --concurrency_limit 16 --enable_cuda_graph 1",
                gpu_type=["MI308X-ROCM7"],
            ),
        ],
    )


    # ROCm PD seperation
    native.test_suite(
        name = "smoke_rocm_pd",
        tests = [
            smoke_test(
                name="rocm_pd_qwen3_8b",
                task_info="data/model/qwen3/q_r_new_model_py.json",
                smoke_args= {
                    "prefill": "--test_block_num 10 --warm_up 0 --seq_size_per_block 16 --act_type bf16 --use_swizzleA 1 --use_asm_pa 1 --disable_flashinfer_native 1 --use_aiter_pa 1 --use_local 1 --role_type PREFILL --world_size 1",
                    "decode": "--test_block_num 10 --warm_up 0 --seq_size_per_block 16 --act_type bf16 --use_swizzleA 1 --use_asm_pa 1 --disable_flashinfer_native 1 --use_aiter_pa 1 --use_local 1 --role_type DECODE --world_size 1"
                },
                gpu_type=["MI308X-ROCM7"]
            ),
            shared_smoke_test(
                name="rocm_pd_qwen3_8b_decode_entrance",
                test="rocm_pd_qwen3_8b",
            ),
        ],
    )


    # ROCm Embedding (BERT/RoBERTa)
    native.test_suite(
        name = "smoke_rocm_embedding",
        tests = [
            smoke_test(
                name="rocm_embedding_qwen3_32b_ptpc_fp8",
                task_info="data/model/qwen3/ptpc_q_r_fp8_py.json",
                gpu_type=["MI308X-ROCM7"],
                smoke_args="--reserver_runtime_mem_mb 107813 --use_aiter_pa 1 --seq_size_per_block 16 --fp8_kv_cache 1",
            ),
            smoke_test(
                name="rocm_embedding_bert_st",
                task_info="data/model/bert/q_r.json",
                smoke_args="--seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_embedding_roberta_st",
                task_info="data/model/bert/roberta_q_r.json",
                smoke_args="--seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_embedding_roberta_sparse",
                task_info="data/model/bert/sparse_roberta_q_r.json",
                smoke_args="--task_type SPARSE_EMBEDDING --seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            # TODO(yanquan): ~5% flaky GPU memory access fault on MI308X, likely async memory race
            # in aiter CK attention kernel during forward pass. See build_logs/rocm_colbert_crash_investigation.md
            # smoke_test(
            #     name="rocm_embedding_roberta_colbert",
            #     task_info="data/model/bert/colbert_roberta_q_r.json",
            #     smoke_args="--task_type COLBERT_EMBEDDING --seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
            #     gpu_type=["MI308X-ROCM7"],
            # ),
            smoke_test(
                name="rocm_embedding_bert_classifier",
                task_info="data/model/bert/bert_classifier_q_r.json",
                smoke_args="--seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_embedding_roberta_reranker",
                task_info="data/model/bert/reranker_q_r.json",
                smoke_args="--task_type RERANKER --max_context_batch_size 10 --seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_embedding_roberta_truncate",
                task_info="data/model/bert/reranker_q_r_base.json",
                smoke_args="--task_type RERANKER --max_context_batch_size 10 --act_type FP16 --seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_embedding_bge_reranker_fmha_fallback",
                task_info="data/model/bert/classifier_q_r.json",
                smoke_args="--enable_flashinfer_trt_fmha_v2 0 --enable_open_source_fmha 0 --seq_size_per_block 16 --use_aiter_pa 1 --use_asm_pa 1 --act_type FP16",
                gpu_type=["MI308X-ROCM7"],
            ),
            smoke_test(
                name="rocm_embedding_qwen3_32b_ptpc_fp8_cudagraph",
                task_info="data/model/qwen3/ptpc_q_r_fp8_py.json",
                gpu_type=["MI308X-ROCM7"],
                smoke_args="--enable_cuda_graph 1 --reserver_runtime_mem_mb 107813 --use_aiter_pa 1 --seq_size_per_block 16 --fp8_kv_cache 1",
            ),
        ],
    )

    native.test_suite(
        name = "smoke_rocm_jit_remote_cache",
        tests = ["//rtp_llm/utils/test:jit_cache_qwen3_rocm"],
    )
