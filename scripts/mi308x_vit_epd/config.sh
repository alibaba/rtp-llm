#!/usr/bin/env bash

# 镜像、容器和离线输入
RTP_IMAGE=${RTP_IMAGE:-hub.docker.alibaba-inc.com/isearch/rtp_llm_rocm:0.2.0_0.2.0_2026_12_03_11_17_f55114126}
CONTAINER_NAME=${CONTAINER_NAME:-rtp-epd-vit-on-d}
OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/results/$CONTAINER_NAME"}
PORT_BASE=${PORT_BASE:-30420}
PYTHON_DIR=/opt/conda310/bin
MODEL_ROOT=${MODEL_ROOT:-/local_model_root}
CHECKPOINT_SUBDIR=${CHECKPOINT_SUBDIR:-models/Qwen3.8-Flash-Next-PTPC-FP8}
OFFLINE_CACHE=${OFFLINE_CACHE:-}
RTP_WHEEL=${RTP_WHEEL:-}

# E / ViT。每张卡独立启动一个 TP1 进程，可以与 P 或 D 共卡。
E_GPUS=${E_GPUS:-1,2}
E_PREPROCESS_WORKERS=${E_PREPROCESS_WORKERS:-4}
E_VIT_STREAMS=${E_VIT_STREAMS:-4}
E_ARGS=(
    --vit_separation 1
    --mm_preprocess_max_workers "$E_PREPROCESS_WORKERS"
    --vit_cpp_streams "$E_VIT_STREAMS"
    --use_local_preprocess true
    --use_igraph_cache false
)

# P / Prefill。两张卡组成一个 TP2 进程组。
P_GPUS=${P_GPUS:-4,5}
P_ARGS=(
    --vit_separation 2
    --kv_cache_mem_mb 40960
    --enable_cuda_graph false
    --cache_store_rdma_mode 0
    --load_cache_timeout_ms 180000
)

# D / Decode。两张卡组成一个 TP2 进程组。
D_GPUS=${D_GPUS:-1,2}
D_ARGS=(
    --vit_separation 2
    --kv_cache_mem_mb 61440
    --decode_linear_tail_only true
    --enable_cuda_graph false
    --cache_store_rdma_mode 0
    --load_cache_timeout_ms 180000
)

# FE。CPU 进程，经 D 入口执行 PD 反转。
FE_ARGS=(--vit_separation 2 --warm_up 0)

# E、P、D、FE 共用的模型参数
MODEL_ARGS=(
    --checkpoint_path "/local_model_root/$CHECKPOINT_SUBDIR"
    --tokenizer_path "/local_model_root/$CHECKPOINT_SUBDIR"
    --model_type qwen4_exp
    --dp_size 1
    --max_seq_len 163840
    --max_batch_tokens_size 122880
    --prefill_chunk_size 0
    --max_batch_tokens_without_cache 163840
    --concurrency_limit 16
    --max_context_batch_size 8
    --seq_size_per_block 256
    --kernel_seq_size_per_block 256
    --reuse_cache false
)

# 离线含图请求回放
BENCH_CONCURRENCY=${BENCH_CONCURRENCY:-8}
BENCH_MAX_TOKENS=${BENCH_MAX_TOKENS:-5}
