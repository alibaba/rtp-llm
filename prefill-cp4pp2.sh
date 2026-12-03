#!/bin/bash
set -euo pipefail
test "$(id -u)" = 17015900
cd "$(dirname "$0")"
D="$PWD"
trap 'printf "%s\n" "$?" > "$D/prefill.exit"' EXIT
export HOME=/data0/ruixuan.zrx USER=ruixuan.zrx LOGNAME=ruixuan.zrx
B="$HOME/rtp_llm_dev"
V="$D/exact-runtime/m3pro_prod_20261108/runtime_venv"
deps="$D/deps-cuda"
export PYTHONPATH="$D/deps:$D/rtp:$deps/pydeps"
export LD_LIBRARY_PATH="$D/rtp/rtp_llm/libs:$deps/runtime_cuda_deps/nvshmem:$deps/runtime_cuda_deps/cudnn:$deps/runtime_cuda_deps/nccl:$deps/runtime_cuda_deps/cusparselt:/opt/conda310/lib:/usr/local/cuda/targets/x86_64-linux/lib:$V/lib/python3.10/site-packages/torch/lib"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1 TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}" OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 FAKE_BALANCE_EXPERT=0 PERF_TEST=0
export ACCL_USE_NICS=mlx5_bond_0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export M3PRO_NVFP4_MOE_FULL_INTERMEDIATE=1 LOG_LEVEL=INFO
export XDG_CACHE_HOME="$D/xdg" FLASHINFER_WORKSPACE_BASE="$D/flashinfer" DG_JIT_CACHE_DIR="$D/deep-gemm"
export TORCHINDUCTOR_CACHE_DIR="$D/inductor" LOG_PATH="$D/logs" TORCH_CUDA_PROFILER_DIR="$D/trace" MAGA_SERVER_WORK_DIR="$D"
mkdir -p "$LOG_PATH" "$TORCH_CUDA_PROFILER_DIR" "$XDG_CACHE_HOME/torch/kernels"
export MODEL_SERVICE_CONFIG='{"service_id":"m3pro-pd-cp4pp2-20261203","role_endpoints":[{"group":"default","prefill_endpoint":{"type":"Vipserver","address":"11.163.39.110:21700","protocol":"http","path":"/"},"decode_endpoint":{"type":"Vipserver","address":"11.163.39.113:31420,11.163.39.113:31429,11.163.39.113:31438,11.163.39.113:31447,11.163.39.113:31456,11.163.39.113:31465,11.163.39.113:31474,11.163.39.113:31483","protocol":"http","path":"/"},"vit_endpoint":null,"pd_fusion_endpoint":null}],"master_endpoint":null,"use_local":true}'
target=/mnt/hf3fs/3fs/liukan.lk/models/MiniMax-M3-Pro-NVFP4-private
draft=/mnt/hf3fs/3fs/models/rtp_llm_artifacts_ruixuan_zrx/m3pro_dspark_draft
test -r "$target/config.json" && test -r "$draft/config.json"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | tee "$D/gpu-before.csv" | awk -F, '{n++; if ($2+0>512 || $3+0) bad=1} END{exit bad || n!=8}'
grep -E 'oom|^max' /sys/fs/cgroup/memory.events > "$D/cgroup-before.txt" || true
test -z "$(ss -H -ltn '( sport = :21700 )')"
ulimit -c 0
common=(--model_type minimax_m3pro --checkpoint_path "$target" --load_method fastsafetensors
 --world_size 8 --local_world_size 8 --worker_info_port_num 9 --ep_size 4 --max_seq_len 81920
 --seq_size_per_block 16 --kernel_seq_size_per_block 16 --act_type BF16 --fp8_kv_cache 1
 --cache_store_rdma_mode "${M3PRO_RDMA:-0}" --use_local 1 --warm_up 0 --fake_balance_expert false
 --sp_type dspark --sp_model_type minimax_m3pro_dspark --sp_checkpoint_path "$draft" --gen_num_per_cycle 7
 --moe_strategy mega_moe_se --load_cache_timeout_ms 240000 --max_rpc_timeout_ms 600000)
export M3PRO_CP_PREFILL_LOCAL_MOE_PLAN=1 M3PRO_CP_FUSED_MAIN_Q=1 M3PRO_CP_NATIVE_INDEX_SCORE=1 M3PRO_CP_PACKED_KV=1
export RTP_LLM_M3PRO_FMHA_RAW_OVER_WINDOW=1 M3PRO_PREFILL_COMPLETE_SCORE_STORE=1
export M3PRO_CP_PREFILL_PAIR_QUERY_ORDER=1 RTP_LLM_M3PRO_PREFILL_ROUTER_FP32_FROM_NORM=1
"$V/bin/python" -m rtp_llm.start_server "${common[@]}" --role_type PREFILL --start_port 21700 \
 --remote_rpc_server_ip 11.163.39.113 --remote_server_port 31420 \
 --tp_size 4 --dp_size 1 --pp_size 2 --prefill_cp_size 4 --cp_rotate_method ALL_GATHER --prefill_cp_kv_cache_sharded 1 \
 --max_batch_tokens_size 2000000 --prefill_chunk_size "${M3PRO_PREFILL_CHUNK:-196608}" --max_context_batch_size 24 \
 --max_batch_tokens_without_cache 131072 --cp_force_single_prefill false --test_block_num 16384 \
 --reuse_cache 1 --enable_cuda_graph 0 --concurrency_limit 256 --prefill_max_wait_timeout_ms 600000